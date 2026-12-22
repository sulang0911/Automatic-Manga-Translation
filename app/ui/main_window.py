"""
app/ui/main_window.py
Apple HIG Desktop Application Shell.
Integrates Sidebar Navigation Rail, Chapter Queue, Canvas Viewport, and Action Toolbar.
"""
import os
import copy
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
import cv2

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QPushButton, QLabel, QSplitter, QProgressBar,
    QButtonGroup, QFrame, QSlider, QCheckBox, QToolButton, QFileDialog, QComboBox,
    QApplication, QTextEdit, QPlainTextEdit, QLineEdit, QMenu
)
from PyQt6.QtCore import Qt, QSize, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QIcon, QKeySequence, QShortcut, QColor, QDragEnterEvent, QDropEvent

from app.core.config import AppConfig
from app.core.models import TranslationBlock, StyleConfig
from app.core.typography.engine import TypographyEngine
from app.core.inpaint.color_analyzer import refresh_blocks_text_colors
from app.core.undo_manager import UndoManager, PageSnapshot, are_blocks_equal
from app.core.pipeline.exporter import MangaExporter
from app.core.pipeline.utils import (
    extract_onomatopoeia_mode,
    extract_skip_interjections,
    partition_render_blocks,
    prepare_render_base,
)
from app.core.cache.cache_manager import get_cache_manager, safe_cv2_imread, safe_cv2_imwrite
from app.ui.theme.tokens import get_tokens, build_stylesheet
from app.ui.theme.icons import get_icon
from app.ui.widgets.card import CardWidget
from app.ui.widgets.segmented_control import SegmentedControl
from app.ui.widgets.progress_pill import ProgressPill
from app.ui.widgets.toast import Toast
from app.ui.widgets.drag_overlay import DragDropOverlay
from app.ui.widgets.shortcuts_dialog import ShortcutsDialog
from app.ui.widgets.batch_progress_pill import BatchProgressPill
from app.ui.canvas.canvas_view import MangaCanvasView
from app.ui.sidebar.nav_rail import NavRail
from app.ui.sidebar.page_list import PageListWidget
from app.ui.sidebar.drop_zone import DropZoneWidget
from app.ui.inspector.inspector_panel import InspectorPanel
from app.ui.settings.settings_dialog import SettingsDialog
from app.ui.settings.page_style_dialog import PageStyleDialog


class _ChapterArchiveExportWorker(QThread):
    """Exports all translated chapter pages to a single PDF or ZIP off the UI thread."""

    sig_progress = pyqtSignal(int, str)
    sig_finished = pyqtSignal(bool, str)

    def __init__(self, items: List[Dict[str, Any]], config: Dict[str, Any], output_path: str, fmt: str, parent=None):
        super().__init__(parent)
        self.items = items
        self.config = config
        self.output_path = output_path
        self.fmt = fmt
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def _prepare_page_for_archive(
        self,
        idx: int,
        item: Dict[str, Any],
        stage_dir: str,
        cache_mgr,
        typo_eng: TypographyEngine,
    ) -> Tuple[int, Optional[str]]:
        import shutil

        if self._is_cancelled:
            return idx, None
        img_path = item.get("path", "")
        if not img_path or not os.path.exists(img_path):
            return idx, None
        is_done = str(item.get("status", "")).lower() in ("completed", "done") or cache_mgr.is_fully_translated(img_path)
        if not is_done:
            return idx, None

        stem = os.path.splitext(os.path.basename(img_path))[0]
        is_pdf = (str(self.fmt).lower() == "pdf")
        compressed = False if is_pdf else MangaExporter.is_export_compressed(self.config)
        target_ext, target_fmt = (".jpg", "JPEG") if is_pdf else MangaExporter.resolve_export_format(img_path, compressed=compressed)
        cached_rendered = cache_mgr.resolve_cache_image_path(img_path, "rendered")

        if cached_rendered:
            cache_ext = os.path.splitext(cached_rendered)[1].lower()
            # PDF embeds any cached format directly; ZIP links cache directly when extension already matches target_ext.
            if is_pdf or cache_ext == target_ext:
                dst = os.path.join(stage_dir, f"{idx + 1:04d}_{stem}{cache_ext}")
                try:
                    os.link(cached_rendered, dst)
                except OSError:
                    shutil.copy2(cached_rendered, dst)
                return idx, dst

        rendered = None
        if cached_rendered:
            rendered = safe_cv2_imread(cached_rendered)
        else:
            full_c = cache_mgr.load_page_cache(img_path, load_images=True, load_erased=True, load_rendered=False)
            base_bg = full_c.get("erased_img")
            if base_bg is None:
                base_bg = safe_cv2_imread(img_path)
            if base_bg is not None:
                c_blocks = full_c.get("blocks", [])
                eff_cfg = item.get("style") or full_c.get("page_style") or self.config
                onoma_mode = extract_onomatopoeia_mode(eff_cfg)
                skip_interj = extract_skip_interjections(eff_cfg)
                render_blocks, ignored_blocks = partition_render_blocks(
                    c_blocks, onoma_mode, skip_interjections=skip_interj
                )
                orig_cv = safe_cv2_imread(img_path) if (ignored_blocks and full_c.get("erased_img") is not None) else None
                render_base = prepare_render_base(base_bg, orig_cv, render_blocks, ignored_blocks)
                rendered = typo_eng.render_translations(render_base, render_blocks, eff_cfg)
            auto_save = self.config.get("auto_save_cache", True) if isinstance(self.config, dict) else getattr(self.config, "auto_save_cache", True)
            if rendered is not None and auto_save:
                cache_mgr.save_page_cache(img_path, rendered_img=rendered)
            del full_c, base_bg

        if rendered is None:
            return idx, None

        dst = os.path.join(stage_dir, f"{idx + 1:04d}_{stem}{target_ext}")
        ok_w = MangaExporter.export_single_image(rendered, dst, fmt=target_fmt, compressed=compressed)
        del rendered
        return idx, (dst if ok_w else None)

    def run(self):
        import concurrent.futures
        import shutil
        import tempfile

        stage_dir = tempfile.mkdtemp(prefix="amt_archive_exp_")
        cache_mgr = get_cache_manager()
        cfg_cache_fmt = self.config.get("cache_format") if isinstance(self.config, dict) else getattr(self.config, "cache_format", None)
        if cfg_cache_fmt:
            cache_mgr.set_cache_format(cfg_cache_fmt)
        typo_eng = TypographyEngine()
        staged_paths: List[str] = []
        total = max(1, len(self.items))
        try:
            max_workers = min(6, max(2, os.cpu_count() or 2))
            staged_map: Dict[int, str] = {}
            completed = 0
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="AMT-ArchiveExport"
            ) as pool:
                pending = {
                    pool.submit(self._prepare_page_for_archive, idx, item, stage_dir, cache_mgr, typo_eng)
                    for idx, item in enumerate(self.items)
                }
                while pending:
                    if self._is_cancelled:
                        for fut in pending:
                            fut.cancel()
                        self.sig_finished.emit(False, "整话导出已取消。")
                        return
                    done, pending = concurrent.futures.wait(
                        pending, timeout=0.25, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done:
                        idx_r, dst_r = fut.result()
                        completed += 1
                        if dst_r:
                            staged_map[idx_r] = dst_r
                        pct = min(85, int((completed / total) * 85))
                        self.sig_progress.emit(pct, f"正在收集页面 ({completed}/{total})...")

            staged_paths = [staged_map[i] for i in sorted(staged_map)]

            if not staged_paths:
                self.sig_finished.emit(False, "当前列表中暂无已翻译或已缓存的页面可导出！")
                return

            self.sig_progress.emit(90, f"正在打包 {os.path.basename(self.output_path)}...")
            if self.fmt == "pdf":
                ok = MangaExporter.compile_chapter_pdf(staged_paths, self.output_path)
            else:
                ok = MangaExporter.package_chapter_zip(staged_paths, self.output_path)

            if ok:
                self.sig_progress.emit(100, "导出完成")
                self.sig_finished.emit(True, f"成功导出 {len(staged_paths)} 页至: {os.path.basename(self.output_path)}")
            else:
                self.sig_finished.emit(False, "整话导出失败，请检查目标路径权限。")
        except Exception as e:
            self.sig_finished.emit(False, f"整话导出出错: {e}")
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)


class MainWindow(QMainWindow):
    """
    Apple Human Interface Guidelines Desktop Application Window.
    Provides responsive 60 FPS workspace for manga OCR, inpainting, AI translation,
    and side-by-side or split-slider visual inspection.
    """

    def __init__(self, theme: Optional[str] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("🌌 AetherLens — 漫画智能翻译工作台 (PyQt6)")
        self.resize(1380, 880)
        self.setMinimumSize(1000, 650)
        self.setAcceptDrops(True)

        self.config = AppConfig.load("desktop_config.json")
        effective_theme = theme or getattr(self.config, "theme", "dark") or "dark"
        self._current_theme = effective_theme
        tokens = get_tokens(effective_theme)
        sheet = build_stylesheet(tokens)
        app_inst = QApplication.instance()
        if app_inst and app_inst.styleSheet() != sheet:
            app_inst.setStyleSheet(sheet)
        self.setStyleSheet(sheet)
        get_cache_manager().set_cache_format(getattr(self.config, "cache_format", "bmp"))
        self.typo_engine = TypographyEngine()
        self.undo_manager = UndoManager(max_depth=10, max_bitmap_snapshots=4)
        self._recent_memory_paths: List[str] = []
        self._pending_drag_snapshot: Optional[PageSnapshot] = None
        self._pending_inspector_snapshot: Optional[PageSnapshot] = None
        self.current_image_data: Optional[Dict[str, Any]] = None

        from app.core.translation import TranslationManager
        if hasattr(self.config, "glossary"):
            TranslationManager.get_instance().set_glossary(self.config.glossary)

        self.active_worker: Optional["PipelineWorker"] = None
        self.active_batch_worker: Optional["BatchWorker"] = None
        self.block_worker: Optional["BlockOcrTranslateWorker"] = None
        self.active_archive_worker: Optional[_ChapterArchiveExportWorker] = None

        # 300ms Debounce Timer for live editing re-renders
        self._rerender_timer = QTimer(self)
        self._rerender_timer.setSingleShot(True)
        self._rerender_timer.setInterval(300)
        self._rerender_timer.timeout.connect(lambda: self._re_render_current_page(async_cache_save=True))

        self._init_ui()
        self._init_shortcuts()
        self.toast = Toast(self)
        self.drag_overlay = DragDropOverlay(self)
        self.batch_pill = BatchProgressPill(self)
        self.batch_pill.sig_cancel_requested.connect(self._cancel_batch)
        self.batch_pill.sig_pause_requested.connect(self._toggle_batch_pause)
        self.batch_pill.sig_open_export_dir.connect(self._open_export_directory)

    def _init_ui(self):
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 1. Canvas Viewport (pre-instantiated for toolbar signal binding)
        self.canvas_view = MangaCanvasView(self)
        self.canvas_view.sig_zoom_changed.connect(self._on_zoom_changed)
        self.canvas_view.sig_view_mode_changed.connect(self._sync_view_mode_buttons)
        self.canvas_view.sig_split_changed.connect(self._on_split_slider_moved_from_canvas)
        self.canvas_view.sig_bubble_selected.connect(self._on_bubble_selected_from_canvas)
        self.canvas_view.sig_bubble_changed.connect(self._on_bubble_moving)
        self.canvas_view.sig_bubble_geometry_start.connect(self._on_bubble_geometry_start)
        self.canvas_view.sig_bubble_commit.connect(self._on_bubble_geometry_changed)
        self.canvas_view.sig_bubble_swap_prev.connect(self._on_canvas_bubble_swap_prev)
        self.canvas_view.sig_bubble_swap_next.connect(self._on_canvas_bubble_swap_next)
        self.canvas_view.sig_bubble_merge_prev.connect(self._on_canvas_bubble_merge_prev)
        self.canvas_view.sig_bubble_merge_next.connect(self._on_canvas_bubble_merge_next)
        self.canvas_view.sig_bubble_delete.connect(self._on_block_deleted)
        self.canvas_view.sig_bubble_created.connect(self._on_bubble_created)
        self.canvas_view.sig_bubble_ocr_requested.connect(self._on_bubble_ocr_requested)
        self.canvas_view.sig_clear_cache_requested.connect(self._on_canvas_clear_cache_requested)
        self.canvas_view.sig_retranslate_requested.connect(self._on_canvas_retranslate_requested)
        self.canvas_view.sig_force_erase_toggled.connect(self._on_force_erase_toggled)
        self.canvas_view.sig_open_style_requested.connect(self._open_current_page_style_dialog)
        self.canvas_view.sig_undo_requested.connect(self._undo)
        self.canvas_view.sig_redo_requested.connect(self._redo)
        self.canvas_view.sig_prev_page.connect(lambda: self._navigate_page(-1))
        self.canvas_view.sig_next_page.connect(lambda: self._navigate_page(1))
        self.canvas_view.sig_shortcuts_requested.connect(self._open_shortcuts_dialog)
        self.canvas_view.sig_commit_bubble_text.connect(self._on_canvas_commit_bubble_text)
        self.canvas_view.sig_open_folder_requested.connect(self._open_folder_dialog)
        self.canvas_view.sig_open_files_requested.connect(self._open_file_dialog)
        self.canvas_view.sig_brush_stroke_completed.connect(self._on_brush_stroke_completed)

        # 2. Action Toolbar
        self.toolbar_widget = self._create_toolbar()
        main_layout.addWidget(self.toolbar_widget)

        # 3. Workspace Splitter [Sidebar | Canvas | Inspector]
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setHandleWidth(1)

        # 3A. Left: Sidebar (NavRail + PageList + DropZone)
        self.queue_panel = self._create_sidebar()
        self.splitter.addWidget(self.queue_panel)

        # 3B. Center: Canvas + Split Slider Bar
        center_container = QWidget(self)
        center_layout = QVBoxLayout(center_container)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addWidget(self.canvas_view)

        # Bottom Split Slider (visible when in split_slider mode)
        self.slider_bar = QFrame(self)
        self.slider_bar.setObjectName("sliderBar")
        self.slider_bar.setFixedHeight(36)
        slider_layout = QHBoxLayout(self.slider_bar)
        slider_layout.setContentsMargins(16, 4, 16, 4)

        orig_label = QLabel("原图", self.slider_bar)
        orig_label.setStyleSheet("font-size: 11px; font-weight: 500;")
        slider_layout.addWidget(orig_label)

        self.split_slider = QSlider(Qt.Orientation.Horizontal, self.slider_bar)
        self.split_slider.setRange(0, 100)
        self.split_slider.setValue(50)
        self.split_slider.valueChanged.connect(self._on_split_slider_changed)
        slider_layout.addWidget(self.split_slider)

        trans_label = QLabel("译图", self.slider_bar)
        trans_label.setStyleSheet("font-size: 11px; font-weight: 600;")
        slider_layout.addWidget(trans_label)

        self.slider_bar.hide()
        center_layout.addWidget(self.slider_bar)

        self.splitter.addWidget(center_container)

        # 3C. Right: Inspector Panel Card
        self.inspector_panel = InspectorPanel(config=self.config, parent=self)
        self.inspector_panel.sig_re_render_requested.connect(lambda: self._re_render_current_page(async_cache_save=True))
        self.inspector_panel.sig_block_updated.connect(self._on_block_updated_from_inspector)
        self.inspector_panel.sig_block_deleted.connect(self._on_block_deleted)
        self.inspector_panel.sig_translate_page_requested.connect(lambda: self._start_pipeline_for_page(mode="translate_only"))
        self.inspector_panel.sig_batch_retranslate_cached_requested.connect(lambda: self._start_batch(force_retranslate=False, retranslate_from_cache=True))
        self.inspector_panel.sig_erase_page_requested.connect(lambda: self._start_pipeline_for_page(mode="inpaint_only"))
        self.inspector_panel.sig_export_page_requested.connect(self._export_current_page)
        self.inspector_panel.sig_open_export_dir_requested.connect(self._open_export_directory)
        self.inspector_panel.sig_add_bubble_requested.connect(self.canvas_view.toggle_draw_tool)
        self.inspector_panel.sig_block_selected.connect(self.canvas_view.select_bubble_by_id)
        self.inspector_panel.sig_blocks_reordered.connect(self._on_blocks_reordered)
        self.inspector_panel.sig_ocr_translate_block_requested.connect(self._on_inspector_ocr_translate_block)
        self.splitter.addWidget(self.inspector_panel)

        # Set sleek macOS proportions [sidebar, canvas, inspector]
        self.splitter.setSizes([220, 880, 280])
        self._saved_sidebar_width = 220
        main_layout.addWidget(self.splitter, 1)

        # 4. Status Bar
        self.status_bar_widget = self._create_status_bar()
        main_layout.addWidget(self.status_bar_widget)

    def _create_sidebar(self) -> QWidget:
        """Constructs the macOS Finder/Preview-style left thumbnail sidebar."""
        container = QWidget(self)
        container.setProperty("class", "sidebar")
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Auxiliary Navigation Rail (kept instantiated for API/tests, hidden by default to avoid double-column bloat)
        self.nav_rail = NavRail(container)
        self.nav_rail.setVisible(False)
        layout.addWidget(self.nav_rail)

        # Clean single-column macOS Sidebar Drawer
        self.sidebar_drawer = QWidget(container)
        drawer_layout = QVBoxLayout(self.sidebar_drawer)
        drawer_layout.setContentsMargins(10, 10, 10, 10)
        drawer_layout.setSpacing(8)

        # Drop Zone
        self.drop_zone = DropZoneWidget(self.sidebar_drawer)
        self.drop_zone.sig_paths_dropped.connect(lambda p: self._on_paths_dropped(p, async_mode=True))
        drawer_layout.addWidget(self.drop_zone)

        # Page List
        self.page_list = PageListWidget(self.sidebar_drawer)
        self.page_list.sig_page_selected.connect(self._on_page_selected)
        self.page_list.sig_page_removed.connect(self._on_page_removed)
        self.page_list.sig_pages_removed.connect(self._on_pages_removed)
        self.page_list.sig_start_batch.connect(lambda: self._start_batch(force_retranslate=False))
        self.page_list.sig_start_retranslate_from_cache.connect(lambda: self._start_batch(force_retranslate=False, retranslate_from_cache=True))
        self.page_list.sig_start_retranslate_all.connect(lambda: self._start_batch(force_retranslate=True))
        self.page_list.sig_clear_requested.connect(self._on_page_list_cleared)
        self.page_list.sig_translate_page.connect(self._on_translate_page_from_list)
        self.page_list.sig_retranslate_page_from_cache.connect(self._on_retranslate_page_from_cache)
        self.page_list.sig_export_page.connect(self._on_export_page_from_list)
        self.page_list.sig_export_all.connect(self._export_all_pages)
        self.page_list.sig_edit_page_style.connect(self._open_page_style_dialog)
        self.page_list.sig_cache_cleared.connect(self._on_page_cache_cleared)
        self.page_list.sig_batch_translate_selected.connect(lambda items: self._start_selected_batch(items, force_retranslate=False))
        self.page_list.sig_retranslate_selected_from_cache.connect(lambda items: self._start_selected_batch(items, force_retranslate=False, retranslate_from_cache=True))
        self.page_list.sig_retranslate_selected.connect(lambda items: self._start_selected_batch(items, force_retranslate=True))
        self.page_list.sig_export_selected.connect(self._export_selected_pages)
        self.page_list.sig_batch_cache_cleared.connect(self._on_pages_cache_cleared)
        self.page_list.sig_count_changed.connect(lambda count: self.drop_zone.set_compact(count > 0))
        drawer_layout.addWidget(self.page_list, 1)

        layout.addWidget(self.sidebar_drawer, 1)

        # Nav rail bindings
        self.nav_rail.sig_toggle_sidebar.connect(self.toggle_sidebar)
        self.nav_rail.sig_nav_changed.connect(self._on_nav_rail_changed)

        # Mirror compatibility properties onto queue_panel
        container.list_widget = self.page_list.list_widget
        container.count_badge = self.page_list.count_badge
        container.items_data = self.page_list.items_data
        container.add_paths = self.page_list.add_paths
        container.clear_all = self.page_list.clear_all
        container.update_item_status = self.page_list.update_item_status
        container.sig_image_selected = self.page_list.sig_page_selected

        return container

    def _create_toolbar(self) -> QWidget:
        """Constructs the unified Apple macOS Sonoma/Sequoia window toolbar."""
        toolbar = QFrame(self)
        toolbar.setProperty("class", "toolbar")
        toolbar.setFixedHeight(48)

        layout = QHBoxLayout(toolbar)
        layout.setContentsMargins(14, 6, 14, 6)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        # 1. Left Cluster: Native Sidebar Toggle, Document Title & History
        self.sidebar_toggle_btn = QToolButton(toolbar)
        self.sidebar_toggle_btn.setProperty("class", "icon-action-btn")
        self.sidebar_toggle_btn.setFixedSize(30, 30)
        self.sidebar_toggle_btn.setIcon(get_icon("sidebar_left", color="#98989D", size=16))
        self.sidebar_toggle_btn.setToolTip("显示/隐藏左侧页面栏 (Ctrl+B)")
        self.sidebar_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sidebar_toggle_btn.clicked.connect(lambda: self.toggle_sidebar())
        layout.addWidget(self.sidebar_toggle_btn)

        self.breadcrumb_label = QLabel("📂 工作区", toolbar)
        self.breadcrumb_label.setFixedHeight(30)
        self.breadcrumb_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.breadcrumb_label.setStyleSheet(
            "font-size: 13px; font-weight: 600; color: #F5F5F7; padding: 0px 6px;"
            "background: transparent; border: none;"
        )
        self.breadcrumb_label.setMaximumWidth(200)
        layout.addWidget(self.breadcrumb_label)

        # Subtle Undo & Redo buttons right beside the document title
        self.undo_btn = QToolButton(toolbar)
        self.undo_btn.setProperty("class", "icon-action-btn")
        self.undo_btn.setFixedSize(30, 30)
        self.undo_btn.setIcon(get_icon("undo", color="#98989D", size=14))
        self.undo_btn.setToolTip("撤销 (Ctrl+Z)")
        self.undo_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self._undo)
        layout.addWidget(self.undo_btn)

        self.redo_btn = QToolButton(toolbar)
        self.redo_btn.setProperty("class", "icon-action-btn")
        self.redo_btn.setFixedSize(30, 30)
        self.redo_btn.setIcon(get_icon("redo", color="#98989D", size=14))
        self.redo_btn.setToolTip("重做 (Ctrl+Y / Ctrl+Shift+Z)")
        self.redo_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.redo_btn.setEnabled(False)
        self.redo_btn.clicked.connect(self._redo)
        layout.addWidget(self.redo_btn)

        layout.addStretch()

        # 2. Center Cluster: Centered macOS NSSegmentedControl + Bubble Overlay Switch
        mode_container = QFrame(toolbar)
        mode_container.setObjectName("segmentedControl")
        mode_container.setFixedHeight(30)
        mode_layout = QHBoxLayout(mode_container)
        mode_layout.setContentsMargins(2, 2, 2, 2)
        mode_layout.setSpacing(2)
        mode_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.btn_group = QButtonGroup(self)
        self.btn_group.setExclusive(True)

        mode_specs = [
            ("translated", "译图", "sparkles"),
            ("split_slider", "对比", "split"),
            ("side_by_side", "双联", "columns"),
            ("original", "原图", "eye"),
            ("inpainted", "抹字", "eraser"),
        ]

        self._mode_buttons: Dict[str, QToolButton] = {}
        for idx, (mode_key, label, icon_name) in enumerate(mode_specs):
            btn = QToolButton(mode_container)
            btn.setProperty("class", "segment-btn")
            btn.setFixedHeight(24)
            btn.setMinimumWidth(48)
            btn.setText(label)
            btn.setIcon(get_icon(icon_name, color="#98989D", active_color="#FFFFFF", size=13))
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)

            if idx == 0:
                btn.setChecked(True)

            self.btn_group.addButton(btn, idx)
            self._mode_buttons[mode_key] = btn
            mode_layout.addWidget(btn)

        self.btn_group.idClicked.connect(self._on_segment_button_clicked)
        layout.addWidget(mode_container)

        # Bubble overlay toggle checkbox
        self.bubble_cb = QCheckBox("气泡框", toolbar)
        self.bubble_cb.setFixedHeight(30)
        self.bubble_cb.setChecked(True)
        self.bubble_cb.setToolTip("显示/隐藏画布上的气泡框线")
        self.bubble_cb.setStyleSheet("font-size: 12px; color: #98989D; margin-left: 6px;")
        self.bubble_cb.toggled.connect(self._on_bubble_cb_toggled)
        layout.addWidget(self.bubble_cb)

        layout.addStretch()

        # 3. Right Cluster: Source Language, Page Style, Export, Utility Icons & Primary Run
        self.source_lang_combo = QComboBox(toolbar)
        self.source_lang_combo.setFixedSize(96, 30)
        self.source_lang_combo.setToolTip("漫画源语言 (默认自动识别)")
        self.source_lang_combo.addItems(["自动识别", "日语", "韩语", "英语", "繁体中文", "简体中文"])
        self.source_lang_combo.setCurrentText(getattr(self.config, "source_lang", "自动识别"))
        self.source_lang_combo.currentTextChanged.connect(self._on_source_lang_changed)
        layout.addWidget(self.source_lang_combo)

        # Single Page Typography Style Modal Button
        self.page_style_btn = QPushButton("排版", toolbar)
        self.page_style_btn.setFixedHeight(30)
        self.page_style_btn.setMinimumWidth(68)
        self.page_style_btn.setIcon(get_icon("sparkles", color="#0A84FF", size=13))
        self.page_style_btn.setToolTip("当前单页独立字体与排版样式")
        self.page_style_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.page_style_btn.clicked.connect(self._open_current_page_style_dialog)
        layout.addWidget(self.page_style_btn)

        # Export Button (Dropdown with Single Page & Batch Export)
        self.export_btn = QPushButton("导出", toolbar)
        self.export_btn.setFixedHeight(30)
        self.export_btn.setMinimumWidth(68)
        self.export_btn.setIcon(get_icon("download", color="#98989D", size=13))
        self.export_btn.setToolTip("导出当前页或批量导出全本")
        self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        export_menu = QMenu(self)
        act_export_curr = export_menu.addAction(get_icon("download", color="#0A84FF", size=14), "导出当前页面 (PNG / JPG / WebP / PDF)...")
        act_export_curr.triggered.connect(self._export_current_page)
        act_export_all = export_menu.addAction(get_icon("folder_open", color="#30D158", size=14), "批量导出全本已翻译页面...")
        act_export_all.triggered.connect(self._export_all_pages)
        export_menu.addSeparator()
        act_export_pdf = export_menu.addAction(get_icon("download", color="#FF9F0A", size=14), "导出整话为 PDF...")
        act_export_pdf.triggered.connect(self._export_chapter_pdf)
        act_export_zip = export_menu.addAction(get_icon("download", color="#BF5AF2", size=14), "导出整话为 ZIP 压缩包...")
        act_export_zip.triggered.connect(self._export_chapter_zip)
        self.export_btn.setMenu(export_menu)
        layout.addWidget(self.export_btn)

        # Theme Switcher
        self.theme_btn = QToolButton(toolbar)
        self.theme_btn.setProperty("class", "icon-action-btn")
        self.theme_btn.setFixedSize(30, 30)
        self.theme_btn.setIcon(get_icon("sun" if self._current_theme == "dark" else "moon", color="#98989D", size=15))
        self.theme_btn.setToolTip("切换到亮色模式" if self._current_theme == "dark" else "切换到暗色模式")
        self.theme_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.theme_btn.clicked.connect(self.toggle_theme)
        layout.addWidget(self.theme_btn)

        # Global Settings
        self.settings_btn = QToolButton(toolbar)
        self.settings_btn.setProperty("class", "icon-action-btn")
        self.settings_btn.setFixedSize(30, 30)
        self.settings_btn.setIcon(get_icon("settings", color="#98989D", size=15))
        self.settings_btn.setToolTip("系统偏好设置")
        self.settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.settings_btn.clicked.connect(self._open_settings_dialog)
        layout.addWidget(self.settings_btn)

        # Shortcuts Cheat Sheet Button
        self.help_btn = QToolButton(toolbar)
        self.help_btn.setProperty("class", "icon-action-btn")
        self.help_btn.setFixedSize(30, 30)
        self.help_btn.setIcon(get_icon("help", color="#98989D", size=15))
        self.help_btn.setToolTip("键盘快捷键速查 (?)")
        self.help_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.help_btn.clicked.connect(self._open_shortcuts_dialog)
        layout.addWidget(self.help_btn)

        # Right Inspector Sidebar Toggle (macOS Preview / Pages style)
        self.inspector_toggle_btn = QToolButton(toolbar)
        self.inspector_toggle_btn.setProperty("class", "icon-action-btn")
        self.inspector_toggle_btn.setFixedSize(30, 30)
        self.inspector_toggle_btn.setIcon(get_icon("sidebar_right", color="#98989D", size=16))
        self.inspector_toggle_btn.setToolTip("显示/隐藏右侧属性检查器")
        self.inspector_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.inspector_toggle_btn.clicked.connect(lambda: self._on_nav_rail_changed("inspector"))
        layout.addWidget(self.inspector_toggle_btn)

        layout.addSpacing(2)

        # Primary Action Button: Translate Active Page
        self.run_btn = QPushButton("翻译单页", toolbar)
        self.run_btn.setProperty("class", "primaryBtn")
        self.run_btn.setObjectName("primaryBtn")
        self.run_btn.setMinimumWidth(90)
        self.run_btn.setFixedHeight(30)
        self.run_btn.setIcon(get_icon("play", color="#FFFFFF", size=12))
        self.run_btn.setToolTip("翻译当前选中的漫画单页 (快捷键: Enter)")
        self.run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_btn.clicked.connect(self._on_run_clicked)
        layout.addWidget(self.run_btn)

        # Keep compatibility instances
        self.batch_toolbar_btn = QPushButton("批量", self)
        self.batch_toolbar_btn.hide()
        self.batch_toolbar_btn.clicked.connect(lambda: self._start_batch(force_retranslate=False))
        self.retranslate_toolbar_btn = QPushButton("全部重翻", self)
        self.retranslate_toolbar_btn.hide()
        self.retranslate_toolbar_btn.clicked.connect(lambda: self._start_batch(force_retranslate=True))

        return toolbar

    def _create_status_bar(self) -> QWidget:
        """Constructs the slim macOS Finder-style bottom status bar."""
        status_bar = QFrame(self)
        status_bar.setObjectName("statusBar")
        status_bar.setFixedHeight(24)

        layout = QHBoxLayout(status_bar)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(14)
        layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.status_label = QLabel("就绪", status_bar)
        self.status_label.setObjectName("statusLabel")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.status_label)

        layout.addStretch()

        self.progress_bar = QProgressBar(status_bar)
        self.progress_bar.setFixedSize(110, 5)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        self.status_page_label = QLabel("PAGE: --", status_bar)
        self.status_page_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        self.status_page_label.setStyleSheet("font-size: 11px; color: #98989D;")
        layout.addWidget(self.status_page_label)

        self.status_bubble_label = QLabel("0 BUBBLES", status_bar)
        self.status_bubble_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        self.status_bubble_label.setStyleSheet("font-size: 11px; color: #98989D;")
        layout.addWidget(self.status_bubble_label)

        self.status_zoom_label = QLabel("100%", status_bar)
        self.status_zoom_label.setFixedWidth(44)
        self.status_zoom_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        self.status_zoom_label.setStyleSheet("font-size: 11px; color: #98989D;")
        layout.addWidget(self.status_zoom_label)

        return status_bar

    def _is_text_input_focused(self) -> bool:
        """Returns True if user is currently typing in an editable text input widget."""
        focus_w = QApplication.focusWidget()
        return isinstance(focus_w, (QTextEdit, QPlainTextEdit, QLineEdit))

    def _update_status_bubble_count(self, count: Optional[int] = None):
        """Updates status bar bubble count chip."""
        if not hasattr(self, "status_bubble_label"):
            return
        if count is None:
            blocks = self.current_image_data.get("blocks", []) if self.current_image_data else []
            count = len(blocks)
        self.status_bubble_label.setText(f"{count} BUBBLES")

    def _init_shortcuts(self):
        """Keyboard accelerators."""
        QShortcut(QKeySequence("Ctrl+="), self, self.canvas_view.zoom_in)
        QShortcut(QKeySequence("Ctrl+-"), self, self.canvas_view.zoom_out)
        QShortcut(QKeySequence("Ctrl+0"), self, self.canvas_view.fit_in_view)
        QShortcut(QKeySequence("Ctrl+1"), self, self.canvas_view.reset_zoom)
        QShortcut(QKeySequence("Ctrl+F"), self, self.canvas_view.fit_in_view)
        QShortcut(QKeySequence("Ctrl+B"), self, self.toggle_sidebar)
        QShortcut(QKeySequence("R"), self, self._handle_draw_tool_shortcut)
        QShortcut(QKeySequence("Ctrl+Z"), self, self._handle_undo_shortcut)
        QShortcut(QKeySequence("Ctrl+Y"), self, self._handle_redo_shortcut)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, self._handle_redo_shortcut)
        QShortcut(QKeySequence("?"), self, self._handle_shortcuts_dialog_shortcut)
        QShortcut(QKeySequence("F1"), self, self._open_shortcuts_dialog)
        QShortcut(QKeySequence("1"), self, lambda: self._switch_view_mode_by_index(0))
        QShortcut(QKeySequence("2"), self, lambda: self._switch_view_mode_by_index(1))
        QShortcut(QKeySequence("3"), self, lambda: self._switch_view_mode_by_index(2))
        QShortcut(QKeySequence("4"), self, lambda: self._switch_view_mode_by_index(3))
        QShortcut(QKeySequence("5"), self, lambda: self._switch_view_mode_by_index(4))
        QShortcut(QKeySequence("A"), self, lambda: self._navigate_page_shortcut(-1))
        QShortcut(QKeySequence("D"), self, lambda: self._navigate_page_shortcut(1))
        QShortcut(QKeySequence(Qt.Key.Key_PageUp), self, lambda: self._navigate_page(-1))
        QShortcut(QKeySequence(Qt.Key.Key_PageDown), self, lambda: self._navigate_page(1))

    def _switch_view_mode_by_index(self, index: int):
        if self._is_text_input_focused():
            return
        btn = self.btn_group.button(index)
        if btn:
            btn.setChecked(True)
            self._on_segment_button_clicked(index)

    def _navigate_page_shortcut(self, delta: int):
        if self._is_text_input_focused():
            return
        self._navigate_page(delta)

    def _handle_draw_tool_shortcut(self):
        if self._is_text_input_focused():
            return
        self.canvas_view.toggle_draw_tool()

    def _handle_shortcuts_dialog_shortcut(self):
        if self._is_text_input_focused():
            return
        self._open_shortcuts_dialog()

    # -------------------------------------------------------------------------
    # Event Handlers & View Synchronization
    # -------------------------------------------------------------------------
    def _on_segment_button_clicked(self, btn_id: int):
        id_to_mode = {
            0: "translated",
            1: "split_slider",
            2: "side_by_side",
            3: "original",
            4: "inpainted",
        }
        mode = id_to_mode.get(btn_id, "translated")
        self._on_view_mode_changed(mode)

    def _on_view_mode_changed(self, mode: str):
        """Switches view mode (lazily loading original_cv or erased_img when needed) and manages split-slider bar visibility."""
        if mode in ("original", "split_slider", "side_by_side") and self.current_image_data and getattr(self.canvas_view, "_original_cv", None) is None:
            path = self.current_image_data.get("path")
            orig = self.current_image_data.get("original_cv")
            if orig is None and path and os.path.exists(path):
                orig = safe_cv2_imread(path)
            if orig is not None:
                self.current_image_data["original_cv"] = orig
                self.canvas_view.original_cv = orig
        if mode == "inpainted" and self.current_image_data and self.canvas_view.erased_cv is None:
            path = self.current_image_data.get("path")
            erased = self.current_image_data.get("erased_img")
            if erased is None and path:
                erased = get_cache_manager().load_page_cache(path, load_images=True, load_erased=True, load_rendered=False).get("erased_img")
            if erased is not None:
                self.current_image_data["erased_img"] = erased
                self.canvas_view.erased_cv = erased
        self.canvas_view.set_view_mode(mode)
        if mode == "split_slider":
            self.slider_bar.show()
        else:
            self.slider_bar.hide()

    def _sync_view_mode_buttons(self, mode: str):
        """Syncs segmented buttons when view mode is changed from canvas or shortcuts."""
        btn = self._mode_buttons.get(mode)
        if btn and not btn.isChecked():
            self.btn_group.blockSignals(True)
            btn.setChecked(True)
            self.btn_group.blockSignals(False)
        if mode == "split_slider":
            self.slider_bar.show()
        else:
            self.slider_bar.hide()

    def _on_split_slider_changed(self, value: int):
        ratio = value / 100.0
        self.canvas_view.set_split_position(ratio)

    def _on_split_slider_moved_from_canvas(self, ratio: float):
        self.split_slider.blockSignals(True)
        self.split_slider.setValue(int(ratio * 100))
        self.split_slider.blockSignals(False)

    def _on_bubble_cb_toggled(self, checked: bool):
        self.canvas_view.set_show_bubbles(checked)

    def _on_zoom_changed(self, zoom_factor: float):
        pct = int(zoom_factor * 100)
        self.status_label.setText(f"就绪 | 缩放 {pct}%")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "drag_overlay") and self.drag_overlay:
            self.drag_overlay.setGeometry(self.rect())
        if hasattr(self, "batch_pill") and self.batch_pill:
            x = (self.width() - self.batch_pill.width()) // 2
            y = self.toolbar_widget.height() + 8
            self.batch_pill.move(max(10, x), y)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            if hasattr(self, "drag_overlay"):
                self.drag_overlay.show_overlay()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        if hasattr(self, "drag_overlay"):
            self.drag_overlay.hide_overlay()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent):
        if hasattr(self, "drag_overlay"):
            self.drag_overlay.hide_overlay()
        urls = event.mimeData().urls()
        paths: List[str] = []
        for url in urls:
            if url.isLocalFile():
                paths.append(url.toLocalFile())
        if paths:
            self._on_paths_dropped(paths, async_mode=True)
            event.acceptProposedAction()

    def _finalize_paths_added(self, new_count: int, raw_paths: List[str]):
        if len(self.page_list.items_data) > 0:
            self.drop_zone.set_compact(True)
        if new_count > 0:
            if hasattr(self, "status_label"):
                self.status_label.setText(f"就绪 | 已载入 {new_count} 页")
            self.toast.show_message(f"已成功载入 {new_count} 个漫画页面！", "success")
            if self.current_image_data is None and self.page_list.items_data:
                self.page_list.list_widget.setCurrentRow(0)
                self._on_page_selected(self.page_list.items_data[0])
        elif raw_paths:
            if hasattr(self, "status_label"):
                self.status_label.setText("就绪")
            self.toast.show_message("所选路径已全部在列表中或未检测到支持的漫画图片。", "info")

    def _on_paths_dropped(self, paths: List[str], async_mode: bool = False):
        use_async = async_mode or len(paths) > 15 or any(
            os.path.isfile(p) and p.lower().endswith((".zip", ".cbz"))
            for p in paths if p
        )
        if use_async:
            if hasattr(self, "status_label"):
                self.status_label.setText("正在后台扫描与加载漫画页面...")
            self.page_list.add_paths_async(
                paths, on_finished=lambda n, raw=paths: self._finalize_paths_added(n, raw)
            )
            return

        initial_count = len(self.page_list.items_data)
        self.page_list.add_paths(paths)
        new_count = len(self.page_list.items_data) - initial_count
        self._finalize_paths_added(new_count, paths)

    def _on_page_removed(self, page_id: str):
        self._on_pages_removed([page_id])

    def _on_pages_removed(self, page_ids: List[str]):
        removed_ids = set(page_ids)
        total = len(self.page_list.items_data)
        if total == 0:
            self._on_page_list_cleared()
        elif self.current_image_data and self.current_image_data.get("id") in removed_ids:
            last_row = getattr(self.page_list, "last_removed_row", 0)
            new_idx = max(0, min(total - 1, last_row))
            self.page_list.list_widget.setCurrentRow(new_idx)
            self._on_page_selected(self.page_list.items_data[new_idx])
        else:
            if hasattr(self.canvas_view, "hud"):
                curr_path = self.current_image_data.get("path") if self.current_image_data else None
                curr_idx = -1
                if curr_path:
                    for idx, it in enumerate(self.page_list.items_data):
                        if it.get("path") == curr_path:
                            curr_idx = idx
                            break
                if curr_idx >= 0:
                    self.canvas_view.hud.set_page_info(curr_idx + 1, total)
                else:
                    self.canvas_view.hud.set_page_info(0, total)

    def _navigate_page(self, delta: int):
        """Navigates to previous or next page in the chapter list."""
        if not self.page_list.items_data:
            return
        curr_idx = -1
        curr_path = self.current_image_data.get("path") if self.current_image_data else None
        if curr_path:
            for idx, it in enumerate(self.page_list.items_data):
                if it.get("path") == curr_path:
                    curr_idx = idx
                    break
        if curr_idx == -1:
            new_idx = 0
        else:
            new_idx = max(0, min(len(self.page_list.items_data) - 1, curr_idx + delta))

        if new_idx != curr_idx or curr_idx == -1:
            self.page_list.list_widget.setCurrentRow(new_idx)
            self._on_page_selected(self.page_list.items_data[new_idx])

    def _open_shortcuts_dialog(self):
        """Opens keyboard shortcuts cheat sheet modal."""
        dlg = ShortcutsDialog(self)
        dlg.exec()

    def _open_folder_dialog(self):
        """Opens directory selection dialog."""
        folder = QFileDialog.getExistingDirectory(self, "选择漫画章节文件夹")
        if folder:
            self._on_paths_dropped([folder])

    def _open_file_dialog(self):
        """Opens multiple files selection dialog."""
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择漫画图片文件", "",
            "漫画图片与压缩包 (*.jpg *.jpeg *.png *.webp *.zip);;所有文件 (*.*)"
        )
        if files:
            self._on_paths_dropped(files)

    def _on_canvas_commit_bubble_text(self, block_data: Dict[str, Any], new_text: str):
        """Called when committing translation from the floating canvas in-place editor."""
        block_data["translation"] = new_text
        block_data["translated_text"] = new_text
        self._on_block_updated_from_inspector(block_data)
        self._re_render_current_page()
        self.toast.show_message("气泡译文已更新并即时重绘", "success", duration_ms=1200)

    def _cancel_batch(self):
        """Cancels running batch worker and dismisses batch pill."""
        if self.active_batch_worker and self.active_batch_worker.isRunning():
            self.active_batch_worker.cancel()
        if hasattr(self, "batch_pill"):
            self.batch_pill.hide()
        self.status_label.setText("批处理已取消")
        self.toast.show_message("批处理任务已取消", "info")

    def _toggle_batch_pause(self, paused: bool):
        if self.active_batch_worker:
            if paused:
                self.active_batch_worker.pause()
                self.toast.show_message("批处理已暂停", "info")
            else:
                self.active_batch_worker.resume()
                self.toast.show_message("批处理已恢复", "success")

    def _evict_inactive_page_memory(self, active_path: Optional[str] = None):
        """
        Bounds in-memory numpy arrays across page_list.items_data to at most the 2 most
        recently accessed pages whose caches are already persisted on disk (.amt_cache).
        Prevents 50-200 pages of uncompressed images from exhausting 8GB RAM.
        """
        if not hasattr(self, "_recent_memory_paths"):
            self._recent_memory_paths = []
        if active_path:
            if active_path in self._recent_memory_paths:
                self._recent_memory_paths.remove(active_path)
            self._recent_memory_paths.append(active_path)
        keep_paths = set(self._recent_memory_paths[-24:])
        cache_mgr = get_cache_manager()
        for it in getattr(self.page_list, "items_data", []):
            p = it.get("path")
            if not p or p in keep_paths:
                continue
            if it.get("erased_img") is not None or it.get("translated_img") is not None or it.get("original_img") is not None or it.get("original_cv") is not None:
                c_stat = cache_mgr.has_cache(p)
                if c_stat.get("erased") or c_stat.get("rendered") or c_stat.get("blocks"):
                    it["erased_img"] = None
                    it["translated_img"] = None
                    it.pop("original_img", None)
                    it.pop("original_cv", None)
                    it.pop("img", None)

    def _prefetch_adjacent_translated_page(self, current_path: str):
        """Pre-decodes surrounding translated pages' rendered caches into RAM in a background thread for zero-lag page switching."""
        if not self.isVisible():
            return
        if (self.active_worker and self.active_worker.isRunning()) or (self.active_batch_worker and self.active_batch_worker.isRunning()):
            return
        items = list(getattr(self.page_list, "items_data", []))
        if len(items) <= 1:
            return

        import threading
        seq = getattr(self, "_prefetch_seq", 0) + 1
        self._prefetch_seq = seq

        def _bg_worker(target_seq: int, cur_p: str, snapshot_items: List[Dict[str, Any]]):
            try:
                curr_idx = -1
                for idx, it in enumerate(snapshot_items):
                    if it.get("path") == cur_p:
                        curr_idx = idx
                        break
                if curr_idx < 0:
                    curr_idx = 0

                order: List[int] = []
                for step in range(1, min(16, len(snapshot_items))):
                    if curr_idx + step < len(snapshot_items):
                        order.append(curr_idx + step)
                    if curr_idx - step >= 0:
                        order.append(curr_idx - step)

                cache_mgr = get_cache_manager()
                for idx in order:
                    if getattr(self, "_prefetch_seq", 0) != target_seq:
                        return
                    if (self.active_worker and self.active_worker.isRunning()) or (self.active_batch_worker and self.active_batch_worker.isRunning()):
                        return
                    cand_item = snapshot_items[idx]
                    cand_path = cand_item.get("path")
                    if not cand_path or not os.path.exists(cand_path):
                        continue
                    c_stat = cache_mgr.has_cache(cand_path)
                    if c_stat.get("rendered", False):
                        need_r = cand_item.get("translated_img") is None
                        need_b = not cand_item.get("blocks") and c_stat.get("blocks", False)
                        if not need_r and not need_b:
                            continue
                        cached = cache_mgr.load_page_cache(
                            cand_path,
                            load_images=need_r,
                            load_erased=False,
                            load_rendered=need_r
                        )
                        if need_r and cached.get("rendered_img") is not None:
                            cand_item["translated_img"] = cached["rendered_img"]
                        if need_b and cached.get("blocks"):
                            cand_item["blocks"] = cached["blocks"]
                        if cand_path not in self._recent_memory_paths:
                            self._recent_memory_paths.insert(0, cand_path)
                    elif c_stat.get("erased", False) and c_stat.get("blocks", False) and cand_item.get("translated_img") is None:
                        cached = cache_mgr.load_page_cache(
                            cand_path,
                            load_images=True,
                            load_erased=True,
                            load_rendered=False
                        )
                        c_blocks = cached.get("blocks") or []
                        c_erased = cached.get("erased_img")
                        has_trans = any(
                            bool(getattr(b, "translated_text", "") if hasattr(b, "translated_text") else b.get("translated_text", ""))
                            for b in c_blocks
                        )
                        if c_erased is not None and c_blocks and has_trans:
                            cand_item["blocks"] = c_blocks
                            cand_item["erased_img"] = c_erased
                            page_style = cand_item.get("style") or self.config.style
                            onoma_mode = getattr(page_style, "onomatopoeia_mode", "normal")
                            model_blocks = [
                                b if isinstance(b, TranslationBlock) else TranslationBlock.from_dict(b)
                                for b in c_blocks
                            ]
                            render_blocks = [
                                b for b in model_blocks
                                if b.type != "onomatopoeia" or onoma_mode != "ignore" or getattr(b, "force_erase", False)
                            ]
                            rendered_bg = self.typo_engine.render_page(c_erased, render_blocks, page_style)
                            if rendered_bg is not None:
                                cand_item["translated_img"] = rendered_bg
                                cache_mgr.save_page_cache(cand_path, rendered_img=rendered_bg)
                                if cand_path not in self._recent_memory_paths:
                                    self._recent_memory_paths.insert(0, cand_path)
            except Exception:
                pass

        threading.Thread(
            target=_bg_worker,
            args=(seq, current_path, items),
            daemon=True
        ).start()

    def _on_page_selected(self, item_data: Dict[str, Any]):
        path = item_data.get("path")
        if path and os.path.exists(path):
            if self.current_image_data and self.current_image_data.get("path") != path:
                self._flush_pending_edits()
            elif hasattr(self, "_rerender_timer") and self._rerender_timer.isActive():
                self._rerender_timer.stop()
            self.current_image_data = item_data
            self._evict_inactive_page_memory(path)

            cache_mgr = get_cache_manager()
            mem_translated = item_data.get("translated_img")
            mem_erased = item_data.get("erased_img")
            mem_blocks = item_data.get("blocks")
            cv_img = item_data.get("original_cv")

            if mem_translated is not None and mem_blocks is not None and self.canvas_view.view_mode not in ("inpainted", "split_slider", "side_by_side"):
                c_stat = {"rendered": True, "erased": mem_erased is not None, "blocks": True}
            else:
                c_stat = cache_mgr.has_cache(path)

            has_fast_cache = (mem_translated is not None) or c_stat.get("rendered", False) or (mem_erased is not None) or c_stat.get("erased", False)
            need_orig_now = (
                not has_fast_cache
                or self.canvas_view.view_mode in ("split_slider", "side_by_side")
            )

            if cv_img is None and need_orig_now:
                cv_img = safe_cv2_imread(path)
                if cv_img is not None:
                    item_data["original_cv"] = cv_img

            need_erased_now = (
                self.canvas_view.view_mode == "inpainted"
                or (not c_stat.get("rendered", False) and mem_translated is None)
            )
            need_blocks_disk = (not mem_blocks) and c_stat.get("blocks", False)
            need_erased_disk = need_erased_now and (mem_erased is None) and c_stat.get("erased", False)
            need_rendered_disk = (mem_translated is None) and c_stat.get("rendered", False)

            if need_blocks_disk or need_erased_disk or need_rendered_disk:
                cached = cache_mgr.load_page_cache(
                    path,
                    load_images=(need_erased_disk or need_rendered_disk),
                    load_erased=need_erased_disk,
                    load_rendered=need_rendered_disk
                )
                cached_blocks = cached.get("blocks")
                blocks = cached_blocks if cached_blocks else (mem_blocks or [])
                cached_erased = cached.get("erased_img")
                erased = cached_erased if cached_erased is not None else mem_erased
                cached_rendered = cached.get("rendered_img")
                translated = cached_rendered if cached_rendered is not None else mem_translated
                if item_data.get("style") is None and cached.get("page_style") is not None:
                    item_data["style"] = cached["page_style"]
                    w_row = self.page_list._item_widgets.get(item_data.get("id"))
                    if w_row and hasattr(w_row, "refresh_style_indicator"):
                        w_row.refresh_style_indicator()
            else:
                blocks = mem_blocks or []
                erased = mem_erased
                translated = mem_translated

            if translated is None and erased is None and cv_img is None:
                cv_img = safe_cv2_imread(path)
                if cv_img is not None:
                    item_data["original_cv"] = cv_img

            if cv_img is not None or translated is not None or erased is not None:
                has_translations = any(
                    bool(getattr(b, "translated_text", "") if hasattr(b, "translated_text") else b.get("translated_text", ""))
                    for b in blocks
                )

                # If blocks exist and have translations, but rendered image not on disk yet, render on demand
                if translated is None and blocks and has_translations and (erased is not None or cv_img is not None):
                    if erased is None and c_stat.get("erased", False):
                        erased = cache_mgr.load_page_cache(
                            path, load_images=True, load_erased=True, load_rendered=False
                        ).get("erased_img")

                    needs_color_repair = any(
                        str((getattr(b, "text_color", "") if hasattr(b, "text_color") else b.get("text_color", "")) or "").upper() == "#3CE8F5"
                        for b in blocks
                    )
                    if needs_color_repair:
                        if cv_img is None:
                            cv_img = safe_cv2_imread(path)
                            if cv_img is not None:
                                item_data["original_cv"] = cv_img
                        if cv_img is not None:
                            refresh_blocks_text_colors(cv_img, blocks)

                    page_style = item_data.get("style") or self.config.style
                    onoma_mode = getattr(page_style, "onomatopoeia_mode", "normal")
                    if erased is None:
                        if cv_img is None:
                            cv_img = safe_cv2_imread(path)
                            if cv_img is not None:
                                item_data["original_cv"] = cv_img
                        if cv_img is not None:
                            try:
                                from desktop.core.inpaint_engine import InpaintEngine
                                inpaint_mode = "auto"
                                bubble_dil = 3
                                onoma_dil = 6
                                feather_rad = 4
                                if hasattr(self.config, "inpaint"):
                                    inpaint_mode = getattr(self.config.inpaint, "engine", "auto")
                                elif isinstance(self.config, dict):
                                    inpaint_mode = self.config.get("inpaint", {}).get("engine", self.config.get("inpaint_engine", "auto"))
                                if hasattr(self.config, "style"):
                                    bubble_dil = getattr(self.config.style, "bubble_dilation", 3)
                                    onoma_dil = getattr(self.config.style, "onomatopoeia_dilation", 6)
                                    feather_rad = getattr(self.config.style, "feather_radius", 4)
                                elif isinstance(self.config, dict):
                                    bubble_dil = self.config.get("bubble_dilation", 3)
                                    onoma_dil = self.config.get("onomatopoeia_dilation", 6)
                                    feather_rad = self.config.get("feather_radius", 4)

                                inpaint_eng = InpaintEngine(mode=inpaint_mode)
                                erased = inpaint_eng.inpaint(
                                    cv_img, blocks,
                                    bubble_dilation=bubble_dil,
                                    onomatopoeia_dilation=onoma_dil,
                                    feather_radius=feather_rad,
                                    onomatopoeia_mode=onoma_mode,
                                    skip_interjections=extract_skip_interjections(page_style),
                                )
                                cache_mgr.save_page_cache(path, erased_img=erased)
                            except Exception as e:
                                print(f"[-] Auto inpaint on select error: {e}")

                    base_bg = erased if erased is not None else cv_img
                    model_blocks = [
                        b if isinstance(b, TranslationBlock) else TranslationBlock.from_dict(b)
                        for b in blocks
                    ]
                    try:
                        render_blocks, ignored_blocks = partition_render_blocks(
                            model_blocks, onoma_mode, skip_interjections=extract_skip_interjections(page_style)
                        )
                        if ignored_blocks and erased is not None and cv_img is None:
                            cv_img = safe_cv2_imread(path)
                            if cv_img is not None:
                                item_data["original_cv"] = cv_img
                        render_base = prepare_render_base(base_bg, cv_img, render_blocks, ignored_blocks)
                        translated = self.typo_engine.render_page(render_base, render_blocks, page_style)
                        if self.isVisible():
                            import threading
                            threading.Thread(
                                target=cache_mgr.save_page_cache,
                                kwargs={"image_path": path, "rendered_img": translated},
                                daemon=True
                            ).start()
                        else:
                            cache_mgr.save_page_cache(path, rendered_img=translated)
                    except Exception as e:
                        print(f"[-] Auto render on select error: {e}")

                self.current_image_data["blocks"] = blocks
                self.current_image_data["erased_img"] = erased
                self.current_image_data["translated_img"] = translated

                # Pre-switch view_mode BEFORE set_data so set_data only converts the active mode's QPixmap!
                if translated is not None or (erased is not None and has_translations):
                    if self.canvas_view.view_mode in ("original", "inpainted"):
                        self.canvas_view.view_mode = "translated"
                        if hasattr(self, "_mode_buttons") and "translated" in self._mode_buttons:
                            self._mode_buttons["translated"].setChecked(True)
                elif translated is None and (not blocks or not has_translations):
                    if self.canvas_view.view_mode == "translated":
                        self.canvas_view.view_mode = "original"
                        if hasattr(self, "_mode_buttons") and "original" in self._mode_buttons:
                            self._mode_buttons["original"].setChecked(True)

                if self.canvas_view.view_mode in ("original", "split_slider", "side_by_side") and cv_img is None:
                    cv_img = safe_cv2_imread(path)
                    if cv_img is not None:
                        item_data["original_cv"] = cv_img

                self.canvas_view.set_data(cv_img, translated_cv=translated, erased_cv=erased, blocks=blocks, image_path=path)
                self.canvas_view.fit_in_view()
                self.inspector_panel.set_blocks(blocks)

                # Update breadcrumb and status chips
                fname = os.path.basename(path)
                if hasattr(self, "breadcrumb_label"):
                    metrics = self.breadcrumb_label.fontMetrics()
                    elided = metrics.elidedText(f"📂 {fname}", Qt.TextElideMode.ElideMiddle, 190)
                    self.breadcrumb_label.setText(elided)
                    self.breadcrumb_label.setToolTip(path)
                if hasattr(self, "status_page_label"):
                    self.status_page_label.setText(f"PAGE: {fname}")
                self._update_status_bubble_count(len(blocks))

                # Update HUD pager info
                if hasattr(self, "page_list") and self.page_list.items_data and hasattr(self.canvas_view, "hud"):
                    curr_idx = -1
                    for idx, it in enumerate(self.page_list.items_data):
                        if it.get("path") == path:
                            curr_idx = idx
                            break
                    if curr_idx >= 0:
                        self.canvas_view.hud.set_page_info(curr_idx + 1, len(self.page_list.items_data))
                    else:
                        self.canvas_view.hud.set_page_info(0, len(self.page_list.items_data))
                if self.isVisible():
                    self._save_workspace_session()
                    if translated is not None:
                        self._prefetch_adjacent_translated_page(path)

    def _on_zoom_changed(self, zoom: float):
        """Updates zoom percentage chip on status bar and status label."""
        zoom_text = f"{int(round(zoom * 100))}%"
        if hasattr(self, "status_zoom_label"):
            self.status_zoom_label.setText(zoom_text)
        if hasattr(self, "status_label"):
            curr = self.status_label.text()
            if "(" in curr:
                base = curr.split("(")[0].strip()
            else:
                base = curr
            self.status_label.setText(f"{base} ({zoom_text})")

    def _on_bubble_selected_from_canvas(self, block_data: Dict[str, Any]):
        b_id = block_data.get("id")
        if b_id:
            self.inspector_panel.select_block_by_id(b_id)

    def _on_bubble_moving(self, block_data: Dict[str, Any]):
        """Live syncs block coordinates in current_image_data while dragging without heavy re-render."""
        if not self.current_image_data:
            return
        target_id = str(block_data.get("id"))
        blocks = self.current_image_data.get("blocks", [])
        for b in blocks:
            bid = str(b.get("id") if isinstance(b, dict) else getattr(b, "id", None))
            if bid == target_id:
                if isinstance(b, dict):
                    b.update(block_data)
                else:
                    for k, v in block_data.items():
                        if hasattr(b, k) or str(k).startswith("_"):
                            setattr(b, k, v)
                break
        if self.inspector_panel.selected_block and str(self.inspector_panel.selected_block.get("id")) == target_id:
            if isinstance(self.inspector_panel.selected_block, dict):
                self.inspector_panel.selected_block.update(block_data)
            self.inspector_panel.block_title.setText(
                f"气泡 #{str(target_id)[:6]} (位置: {block_data.get('xmin', 0):.1f}%, {block_data.get('ymin', 0):.1f}%)"
            )

    def _on_bubble_geometry_start(self, block_data: Dict[str, Any]):
        """Captured when user presses mouse on bubble before dragging or resizing."""
        if self.current_image_data:
            self._pending_drag_snapshot = self._take_current_snapshot("调整气泡位置/大小")

    def _on_bubble_geometry_changed(self, block_data: Dict[str, Any]):
        """Committed when user releases mouse after dragging or resizing bubble on canvas."""
        self._on_bubble_moving(block_data)
        if self._pending_drag_snapshot and self.current_image_data:
            current_blocks = self.current_image_data.get("blocks", [])
            serialized_curr = [b if isinstance(b, dict) else (b.to_dict() if hasattr(b, "to_dict") else vars(b)) for b in current_blocks]
            if not are_blocks_equal(self._pending_drag_snapshot.blocks, serialized_curr):
                self.undo_manager.push(self._pending_drag_snapshot)
                self._update_undo_redo_ui()
        self._pending_drag_snapshot = None
        self._re_render_current_page(async_cache_save=True)

    def _on_bubble_created(self, new_block: Dict[str, Any]):
        """Handles manual bubble creation from canvas drag selection."""
        if not self.current_image_data:
            self.toast.show_message("请先载入并选择一张漫画页面！", "warning")
            return

        self._push_undo_snapshot("新建气泡")

        blocks = self.current_image_data.get("blocks", [])
        blocks.append(new_block)
        self.current_image_data["blocks"] = blocks
        path = self.current_image_data.get("path")
        if path:
            try:
                get_cache_manager().save_page_cache(path, blocks=blocks)
            except Exception:
                pass

        # Re-set data to update overlays & inspector
        self.canvas_view.set_data(
            original_cv=self.canvas_view.original_cv,
            translated_cv=self.canvas_view.translated_cv,
            erased_cv=self.canvas_view.erased_cv,
            blocks=blocks
        )
        self.inspector_panel.set_blocks(blocks)
        self.inspector_panel.select_block_by_id(new_block["id"])
        self.inspector_panel.tab_widget.setCurrentIndex(0)
        self.inspector_panel.trans_text_edit.setFocus()
        self._update_status_bubble_count(len(blocks))

        self.toast.show_message(f"已新建气泡 #{str(new_block['id'])[:4]}，可直接在右侧输入译文！", "success")

    def _on_bubble_ocr_requested(self, new_block: Dict[str, Any]):
        """Handles manual box selection for immediate OCR and translation."""
        if not self.current_image_data:
            self.toast.show_message("请先载入并选择一张漫画页面！", "warning")
            return

        self._push_undo_snapshot("框选识别翻译")

        blocks = self.current_image_data.get("blocks", [])
        blocks.append(new_block)
        self.current_image_data["blocks"] = blocks

        # Re-set canvas data to show the new bubble overlay immediately
        self.canvas_view.set_data(
            original_cv=self.canvas_view.original_cv,
            translated_cv=self.canvas_view.translated_cv,
            erased_cv=self.canvas_view.erased_cv,
            blocks=blocks
        )
        self.inspector_panel.set_blocks(blocks)
        self.inspector_panel.select_block_by_id(new_block["id"])
        self._update_status_bubble_count(len(blocks))

        self._start_block_ocr_translate(new_block)

    def _on_inspector_ocr_translate_block(self, block_data: Dict[str, Any]):
        """Handles Inspector button request to OCR and translate the selected block."""
        self._start_block_ocr_translate(block_data)

    def _start_block_ocr_translate(self, target_block: Dict[str, Any]):
        """Launches BlockOcrTranslateWorker for the target block."""
        if not self.current_image_data:
            return

        original_cv = self.canvas_view.original_cv
        if original_cv is None or original_cv.size == 0:
            self.toast.show_message("原图未就绪，无法执行框选识别！", "warning")
            return

        image_path = self.current_image_data.get("path", "")
        all_blocks = self.current_image_data.get("blocks", [])
        existing_erased = self.current_image_data.get("erased_img", self.canvas_view.erased_cv)

        self.progress_bar.show()
        self.progress_bar.setValue(10)
        self.status_label.setText("正在对框选区域执行 OCR 识别与翻译...")

        self._retire_worker_slot("block_worker", wait_ms=200)

        from app.core.pipeline.block_worker import BlockOcrTranslateWorker
        self.block_worker = BlockOcrTranslateWorker(
            image_path=image_path,
            original_cv=original_cv,
            target_block=target_block,
            all_blocks=all_blocks,
            existing_erased=existing_erased,
            config=self.config.to_dict(),
            parent=self
        )
        self.block_worker.sig_progress.connect(self._on_pipeline_progress)
        self.block_worker.sig_completed.connect(self._on_block_ocr_completed)
        self.block_worker.sig_error.connect(self._on_block_ocr_error)
        self.block_worker.start()

    def _on_block_ocr_completed(self, result: Dict[str, Any]):
        sender = self.sender()
        if sender is not None and sender is not self.block_worker:
            return
        target_block = result["target_block"]
        all_blocks = result["blocks"]
        erased_img = result["erased_img"]
        translated_img = result["translated_img"]

        active_sender = sender if sender is not None else self.block_worker
        sender_path = getattr(active_sender, "image_path", None) if active_sender is not None else None
        if sender_path and hasattr(self.page_list, "items_data"):
            for item in self.page_list.items_data:
                if item.get("path") == sender_path:
                    item["blocks"] = all_blocks
                    item["erased_img"] = erased_img
                    item["translated_img"] = translated_img
                    break

        if self.current_image_data is None or (sender_path and self.current_image_data.get("path") != sender_path):
            self.progress_bar.hide()
            return

        self.current_image_data["blocks"] = all_blocks
        self.current_image_data["erased_img"] = erased_img
        self.current_image_data["translated_img"] = translated_img

        self.canvas_view.set_data(
            original_cv=self.canvas_view.original_cv,
            translated_cv=translated_img,
            erased_cv=erased_img,
            blocks=all_blocks
        )
        self.inspector_panel.set_blocks(all_blocks)
        self.inspector_panel.select_block_by_id(target_block.get("id"))
        self._update_status_bubble_count(len(all_blocks))

        # If user was in original view, switch to translated view so they see the rendered text
        if self.canvas_view.view_mode == "original":
            self.canvas_view.set_view_mode("translated")
            if "translated" in self._mode_buttons:
                self._mode_buttons["translated"].setChecked(True)

        self.progress_bar.hide()
        orig_text = str(target_block.get("original_text", "")).strip().replace("\n", " ")
        trans_text = str(target_block.get("translated_text", "")).strip().replace("\n", " ")
        btype = str(target_block.get("type", "") or "").strip().lower()
        if orig_text and not trans_text and btype == "onomatopoeia":
            self.toast.show_message("检测到拟声词，已按设置跳过翻译并保留原图！", "info")
            self.status_label.setText(f"拟声词已跳过翻译: {orig_text[:20]}")
        elif orig_text:
            self.toast.show_message(f"已识别并翻译: 【{orig_text[:12]}】→【{trans_text[:12]}】", "success")
            self.status_label.setText(f"框选识别翻译完成: {orig_text[:20]} -> {trans_text[:20]}")
        else:
            self.toast.show_message("框选区域未检测到文字，已创建气泡框供输入！", "info")
            self.status_label.setText("框选区域未检测到文字")

    def _on_block_ocr_error(self, err_msg: str):
        sender = self.sender()
        if sender is not None and sender is not self.block_worker:
            return
        self.progress_bar.hide()
        self.toast.show_message(err_msg, "error")
        self.status_label.setText(f"框选识别失败: {err_msg}")

    def _on_canvas_bubble_swap_prev(self, block_id: str):
        self._push_undo_snapshot("对调气泡翻译")
        self.inspector_panel.select_block_by_id(block_id)
        self.inspector_panel._on_swap_prev_clicked()

    def _on_canvas_bubble_swap_next(self, block_id: str):
        self._push_undo_snapshot("对调气泡翻译")
        self.inspector_panel.select_block_by_id(block_id)
        self.inspector_panel._on_swap_next_clicked()

    def _on_canvas_bubble_merge_prev(self, block_id: str):
        self._push_undo_snapshot("合并气泡")
        self.inspector_panel.select_block_by_id(block_id)
        self.inspector_panel._on_merge_prev_clicked()

    def _on_canvas_bubble_merge_next(self, block_id: str):
        self._push_undo_snapshot("合并气泡")
        self.inspector_panel.select_block_by_id(block_id)
        self.inspector_panel._on_merge_next_clicked()

    def _on_blocks_reordered(self, blocks: list):
        if not self.current_image_data:
            return
        self._push_undo_snapshot("重排气泡顺序")
        self.current_image_data["blocks"] = blocks
        self.canvas_view.blocks = blocks
        self.canvas_view._rebuild_bubbles()
        self._update_status_bubble_count(len(blocks))
        path = self.current_image_data.get("path")
        if path:
            get_cache_manager().save_page_cache(path, blocks=blocks)
        self._re_render_current_page()

    def _on_brush_stroke_completed(self, pts: list):
        if not hasattr(self, "current_image_data") or not self.current_image_data:
            return
        if not pts or len(pts) < 2:
            return

        import cv2
        import numpy as np

        original_cv = getattr(self.canvas_view, "original_cv", None)
        if original_cv is None:
            original_cv = self.current_image_data.get("original_cv")
        if original_cv is None:
            original_cv = self.current_image_data.get("img")
        if original_cv is None:
            path = self.current_image_data.get("path")
            if path and os.path.exists(path):
                original_cv = safe_cv2_imread(path)
        if original_cv is None:
            return

        h, w = original_cv.shape[:2]
        
        # Load or create manual_mask
        manual_mask = self.current_image_data.get("manual_mask")
        if manual_mask is None:
            manual_mask = np.zeros((h, w), dtype=np.uint8)

        # Draw polyline on manual mask
        np_pts = np.array(pts, dtype=np.int32)
        cv2.polylines(manual_mask, [np_pts], isClosed=False, color=255, thickness=16)

        self.current_image_data["manual_mask"] = manual_mask
        self.toast.show_message("应用手动笔刷中...", "info")
        self._start_pipeline_for_page(mode="inpaint_only")

    def _on_block_updated_from_inspector(self, block_data: Dict[str, Any]):
        if not self.current_image_data:
            return
        if self._pending_inspector_snapshot is None:
            self._pending_inspector_snapshot = self._take_current_snapshot("修改气泡内容/样式")
        if "translation" in block_data and "translated_text" not in block_data:
            block_data["translated_text"] = block_data["translation"]
        elif "translated_text" in block_data and "translation" not in block_data:
            block_data["translation"] = block_data["translated_text"]
        target_id = str(block_data.get("id"))
        blocks = self.current_image_data.get("blocks", [])
        for idx, b in enumerate(blocks):
            bid = str(b.get("id") if isinstance(b, dict) else getattr(b, "id", None))
            if bid == target_id:
                if isinstance(b, dict):
                    b.update(block_data)
                else:
                    for k, v in block_data.items():
                        if hasattr(b, k) or str(k).startswith("_"):
                            setattr(b, k, v)
                break
        self.canvas_view.update_bubble_item(block_data)
        self.current_image_data["_dirty_blocks"] = True
        self._schedule_rerender()

    def _on_block_deleted(self, block_id: str):
        if self.current_image_data and "blocks" in self.current_image_data:
            blocks = self.current_image_data["blocks"]
            target_block = next(
                (b for b in blocks if str(b.get("id") if isinstance(b, dict) else getattr(b, "id", None)) == str(block_id)),
                None
            )
            if target_block is None:
                return

            # Merge any pre-drag or merged box metadata from canvas BubbleItem / InspectorPanel
            meta_sources = [it.block_data for it in getattr(self.canvas_view, "bubble_items", [])] + [
                ib for ib in getattr(self.inspector_panel, "current_blocks", []) if isinstance(ib, dict)
            ]
            for src in meta_sources:
                if str(src.get("id", "")) == str(block_id):
                    for meta_k in ("_orig_box", "_orig_polygon", "_merged_boxes"):
                        val = src.get(meta_k)
                        if val is None:
                            continue
                        if isinstance(target_block, dict):
                            if target_block.get(meta_k) is None:
                                target_block[meta_k] = val
                        elif getattr(target_block, meta_k, None) is None:
                            setattr(target_block, meta_k, val)

            path = self.current_image_data.get("path")
            original_cv = getattr(self.canvas_view, "original_cv", None)
            if original_cv is None:
                original_cv = self.current_image_data.get("original_cv")
            if original_cv is None:
                original_cv = self.current_image_data.get("img")
            if original_cv is None and path and os.path.exists(path):
                original_cv = safe_cv2_imread(path)
                if original_cv is not None:
                    self.current_image_data["original_cv"] = original_cv
                    self.canvas_view.original_cv = original_cv

            erased_cv = self.current_image_data.get("erased_img")
            if erased_cv is None:
                erased_cv = getattr(self.canvas_view, "erased_cv", None)
            if erased_cv is None and path:
                cached = get_cache_manager().load_page_cache(
                    path, load_images=True, load_erased=True, load_rendered=False
                )
                erased_cv = cached.get("erased_img")
                if erased_cv is not None:
                    self.current_image_data["erased_img"] = erased_cv
                    self.canvas_view.erased_cv = erased_cv

            self._push_undo_snapshot("删除气泡")

            remaining_blocks = [
                b for b in blocks
                if str(b.get("id") if isinstance(b, dict) else getattr(b, "id", None)) != str(block_id)
            ]

            if original_cv is not None and erased_cv is not None:
                from app.core.inpaint.restore_helper import restore_block_pixels
                restored_erased = restore_block_pixels(
                    original_img=original_cv,
                    erased_img=erased_cv,
                    deleted_block=target_block,
                    remaining_blocks=remaining_blocks,
                    padding=4
                )
                self.current_image_data["erased_img"] = restored_erased
                self.canvas_view.erased_cv = restored_erased
            elif original_cv is not None:
                self.current_image_data["erased_img"] = original_cv.copy()
                self.canvas_view.erased_cv = original_cv.copy()

            self.current_image_data["blocks"] = remaining_blocks
            self.inspector_panel.set_blocks(remaining_blocks)
            self.canvas_view.blocks = remaining_blocks
            self.canvas_view._rebuild_bubbles()
            self._update_status_bubble_count(len(remaining_blocks))

            # Immediately persist updated blocks and restored erased_img to local disk cache (.amt_cache)
            if path and self.current_image_data.get("erased_img") is not None:
                get_cache_manager().save_page_cache(
                    path,
                    blocks=remaining_blocks,
                    erased_img=self.current_image_data["erased_img"]
                )

            self._re_render_current_page()

    def _schedule_rerender(self):
        """Starts 300ms debounce timer to prevent lag during rapid slider/text input."""
        self._rerender_timer.start(300)

    def _on_force_erase_toggled(self, block_data: dict):
        if not self.current_image_data:
            return
        blocks = self.current_image_data.get("blocks", [])
        bid = block_data.get("id")
        new_force = bool(block_data.get("force_erase", False))
        target_block = None

        # We need to find the block in current_image_data and update it
        for idx, b in enumerate(blocks):
            cur_id = b.get("id") if isinstance(b, dict) else getattr(b, "id", None)
            if cur_id == bid:
                target_block = b
                if isinstance(b, dict):
                    b["force_erase"] = new_force
                else:
                    b.force_erase = new_force
                break

        path = self.current_image_data.get("path")
        if path:
            get_cache_manager().save_page_cache(path, blocks=blocks)

        self.inspector_panel.set_blocks(blocks)
        if bid:
            self.inspector_panel.sig_block_selected.emit(str(bid))

        if new_force:
            has_trans = bool(str((target_block.get("translated_text", "") if isinstance(target_block, dict) else getattr(target_block, "translated_text", "")) if target_block is not None else "").strip())
            if not has_trans and target_block is not None:
                tb_dict = target_block if isinstance(target_block, dict) else target_block.to_dict()
                self._start_block_ocr_translate(tb_dict)
                return
            self._start_pipeline_for_page(mode="inpaint_only")
        else:
            self._re_render_current_page()

    def _re_render_current_page(self, async_cache_save: bool = False, save_erased: bool = False):
        """Performs live typography re-render onto canvas using current style configuration."""
        if hasattr(self, "_rerender_timer") and self._rerender_timer.isActive():
            self._rerender_timer.stop()

        if not self.current_image_data:
            return

        if self._pending_inspector_snapshot and self.current_image_data:
            current_blocks = self.current_image_data.get("blocks", [])
            serialized_curr = [b if isinstance(b, dict) else (b.to_dict() if hasattr(b, "to_dict") else vars(b)) for b in current_blocks]
            if not are_blocks_equal(self._pending_inspector_snapshot.blocks, serialized_curr):
                self.undo_manager.push(self._pending_inspector_snapshot)
                self._update_undo_redo_ui()
            self._pending_inspector_snapshot = None

        blocks = self.current_image_data.get("blocks", [])

        base_img = self.current_image_data.get("erased_img")
        if base_img is None:
            path = self.current_image_data.get("path")
            if path:
                cached = get_cache_manager().load_page_cache(path, load_images=True)
                base_img = cached.get("erased_img")
                if base_img is not None:
                    self.current_image_data["erased_img"] = base_img

        if base_img is None:
            base_img = getattr(self.canvas_view, "original_cv", None)
        if base_img is None:
            path_fallback = self.current_image_data.get("path")
            if path_fallback and self.current_image_data.pop("_dirty_blocks", False):
                try:
                    get_cache_manager().save_page_cache(
                        path_fallback,
                        blocks=blocks,
                        page_style=self.current_image_data.get("style"),
                    )
                except Exception:
                    pass
            return

        path = self.current_image_data.get("path")

        # If all blocks were deleted, display the clean base image and persist
        if not blocks:
            rendered = base_img.copy()
            self.current_image_data["translated_img"] = rendered
            self.canvas_view.translated_cv = rendered
            self.canvas_view.update_translated_image(rendered, erased_cv=base_img)
            if path:
                cache_mgr = get_cache_manager()
                save_fn = cache_mgr.save_page_cache_async if async_cache_save else cache_mgr.save_page_cache
                save_fn(
                    path,
                    blocks=[],
                    erased_img=base_img,
                    rendered_img=rendered
                )
                self.current_image_data["_dirty_blocks"] = False
            self.status_label.setText("气泡已删除，已还原原图底图")
            return

        orig_cv_for_color = getattr(self.canvas_view, "original_cv", None)
        if orig_cv_for_color is None:
            orig_cv_for_color = self.current_image_data.get("original_cv")
        if orig_cv_for_color is not None and blocks:
            refresh_blocks_text_colors(orig_cv_for_color, blocks)

        page_style = self.current_image_data.get("style") or self.config.style
        onoma_mode = extract_onomatopoeia_mode(page_style)
        all_model_blocks = [
            b if isinstance(b, TranslationBlock) else TranslationBlock.from_dict(b)
            for b in blocks
        ]
        model_blocks, ignored_blocks = partition_render_blocks(
            all_model_blocks, onoma_mode, skip_interjections=extract_skip_interjections(page_style)
        )

        orig_for_ignore = orig_cv_for_color
        if ignored_blocks and orig_for_ignore is None and path and os.path.exists(path):
            orig_for_ignore = safe_cv2_imread(path)
        render_base = prepare_render_base(base_img, orig_for_ignore, model_blocks, ignored_blocks)

        try:
            rendered = self.typo_engine.render_page(render_base, model_blocks, page_style)
            self.current_image_data["translated_img"] = rendered
            self.canvas_view.translated_cv = rendered
            self.canvas_view.update_translated_image(rendered, erased_cv=base_img)
            # Ensure view mode displays translated artwork
            if self.canvas_view.view_mode in ("original", "inpainted"):
                self.canvas_view.set_view_mode("translated")
                if "translated" in self._mode_buttons:
                    self._mode_buttons["translated"].setChecked(True)

            if path:
                full_blocks_to_save = [
                    (b if isinstance(b, TranslationBlock) else TranslationBlock.from_dict(b)) 
                    for b in blocks
                ]
                cache_mgr = get_cache_manager()
                has_eras = (not save_erased) and (cache_mgr.resolve_cache_image_path(path, "erased") is not None)
                save_fn = cache_mgr.save_page_cache_async if async_cache_save else cache_mgr.save_page_cache
                save_fn(
                    path,
                    blocks=full_blocks_to_save,
                    erased_img=None if has_eras else base_img,
                    rendered_img=rendered,
                    page_style=self.current_image_data.get("style")
                )
                self.current_image_data["_dirty_blocks"] = False
                has_any_trans = any(
                    bool(getattr(b, "translated_text", "") if hasattr(b, "translated_text") else b.get("translated_text", ""))
                    for b in full_blocks_to_save
                )
                page_id = self.current_image_data.get("id")
                if has_any_trans and page_id and hasattr(self.page_list, "update_item_status"):
                    self.page_list.update_item_status(page_id, "completed", "已完成")
            self.status_label.setText("排版重绘完成并已自动保存")
        except Exception as e:
            self.status_label.setText(f"重排版失败: {e}")

    def toggle_sidebar(self, *args, force_state: Optional[bool] = None, **kwargs):
        """Collapses or expands the sidebar drawer and dynamically redistributes splitter width."""
        is_visible = self.sidebar_drawer.isVisible()
        new_state = (not is_visible) if force_state is None else force_state
        if new_state == is_visible:
            return

        sizes = self.splitter.sizes()
        nav_w = self.nav_rail.width() if (hasattr(self, "nav_rail") and self.nav_rail.isVisible()) else 0

        if not new_state:
            # Collapsing: save current sidebar width and collapse sidebar cleanly
            current_total_w = sizes[0] if sizes else 220
            if current_total_w > nav_w + 50:
                self._saved_sidebar_width = current_total_w
            else:
                self._saved_sidebar_width = getattr(self, "_saved_sidebar_width", 220)

            self.sidebar_drawer.setVisible(False)
            self.queue_panel.setFixedWidth(nav_w)
            reclaimed = max(0, current_total_w - nav_w)
            canvas_w = sizes[1] if len(sizes) > 1 else 840
            insp_w = sizes[2] if len(sizes) > 2 else 280
            self.splitter.setSizes([nav_w, canvas_w + reclaimed, insp_w])
            self.nav_rail.set_collapsed_icon(True)
            self.status_label.setText("已折叠页面列表（沉浸画布模式）")
        else:
            # Expanding: restore full drawer
            target_w = getattr(self, "_saved_sidebar_width", 220)
            target_w = max(target_w, nav_w + 180)
            self.queue_panel.setMinimumWidth(0)
            self.queue_panel.setMaximumWidth(16777215)
            self.sidebar_drawer.setVisible(True)
            current_w = sizes[0] if sizes else nav_w
            canvas_w = sizes[1] if len(sizes) > 1 else 800
            insp_w = sizes[2] if len(sizes) > 2 else 280
            diff = max(0, target_w - current_w)
            self.splitter.setSizes([target_w, max(100, canvas_w - diff), insp_w])
            self.nav_rail.set_collapsed_icon(False)
            self.status_label.setText("已展开页面列表")

    def _on_nav_rail_changed(self, key: str):
        """Handles navigation rail section switches."""
        if key == "pages":
            if not self.sidebar_drawer.isVisible():
                self.toggle_sidebar(force_state=True)
            else:
                self.toggle_sidebar(force_state=False)
            if self.sidebar_drawer.isVisible():
                self.page_list.setFocus()
        elif key == "inspector":
            is_vis = self.inspector_panel.isVisible()
            self.inspector_panel.setVisible(not is_vis)
            self.status_label.setText("已展开对话框检查器" if not is_vis else "已隐藏对话框检查器（全屏画布模式）")
        elif key == "settings":
            self._open_settings_dialog()

    def _on_translate_page_from_list(self, item_data: Dict[str, Any]):
        """Translates the specific page requested from the context menu."""
        path = item_data.get("path")
        if path:
            from app.core.cache.cache_manager import get_cache_manager
            if not get_cache_manager().has_cache(path)["blocks"]:
                item_data["blocks"] = []
                item_data["erased_img"] = None
                item_data["translated_img"] = None
        self._on_page_selected(item_data)
        self._start_pipeline_for_page(mode="full")

    def _on_retranslate_page_from_cache(self, item_data: Dict[str, Any]):
        """Re-translates and re-renders the specified page using cached OCR text and erased background without re-running OCR."""
        self._on_page_selected(item_data)
        self._start_pipeline_for_page(mode="translate_only")

    def _on_export_page_from_list(self, item_data: Dict[str, Any]):
        """Exports the specific page requested from the context menu."""
        self._on_page_selected(item_data)
        self._export_current_page()

    def _open_export_directory(self):
        """Opens the exported chapter directory in OS file manager."""
        export_dir = getattr(self.config, "export_dir", "") or os.path.join(os.getcwd(), "exported_chapter")
        export_dir = os.path.abspath(export_dir)
        os.makedirs(export_dir, exist_ok=True)
        import subprocess
        subprocess.Popen(f'explorer "{os.path.normpath(export_dir)}"')

    def _on_page_list_cleared(self):
        """Resets drop zone and canvas view when all items are cleared."""
        self.drop_zone.set_compact(False)
        self.current_image_data = None
        self.canvas_view.set_data(None)
        if hasattr(self.canvas_view, "hud"):
            self.canvas_view.hud.set_page_info(0, 0)
        self.inspector_panel.set_blocks([])
        if hasattr(self, "breadcrumb_label"):
            self.breadcrumb_label.setText("📂 工作区")
            self.breadcrumb_label.setToolTip("")
        if hasattr(self, "status_page_label"):
            self.status_page_label.setText("PAGE: --")
        self._update_status_bubble_count(0)
        if self.isVisible():
            self._save_workspace_session()
        self.status_label.setText("就绪 | 页面队列已清空")

    def _on_source_lang_changed(self, lang: str):
        """Updates active source language in application configuration."""
        self.config.source_lang = lang
        from app.core.pipeline.utils import source_lang_to_ocr_lang
        if hasattr(self.config, "ocr") and hasattr(self.config.ocr, "lang"):
            self.config.ocr.lang = source_lang_to_ocr_lang(lang)
        if hasattr(self.config, "save"):
            try:
                self.config.save("desktop_config.json")
            except Exception:
                pass
        self.status_label.setText(f"翻译源语言已切换为: {lang}")

    def _reset_active_canvas_to_original(self, push_undo: bool = True):
        """Resets the currently displayed canvas page back to original image state."""
        if not self.current_image_data:
            return
        if push_undo:
            self._push_undo_snapshot("清除页面缓存")

        path = self.current_image_data.get("path", "")
        self.current_image_data["blocks"] = []
        self.current_image_data["erased_img"] = None
        self.current_image_data["translated_img"] = None

        original_cv = self.current_image_data.get("original_cv")
        if original_cv is None:
            original_cv = self.current_image_data.get("img")
        if original_cv is None and path and os.path.exists(path):
            original_cv = safe_cv2_imread(path)
            if original_cv is not None:
                self.current_image_data["original_cv"] = original_cv
                self.current_image_data["img"] = original_cv

        self.canvas_view.set_data(
            original_cv=original_cv,
            translated_cv=None,
            erased_cv=None,
            blocks=[]
        )
        self.canvas_view.set_view_mode("original")
        if "original" in self._mode_buttons:
            self._mode_buttons["original"].setChecked(True)
        self.inspector_panel.set_blocks([])
        self._update_status_bubble_count(0)

    def _on_page_cache_cleared(self, item_data: Dict[str, Any]):
        """Called when user clears cache for a page from the sidebar right-click menu."""
        path = item_data.get("path", "")
        filename = os.path.basename(path)
        if not self.current_image_data or self.current_image_data.get("path") != path:
            self.toast.show_message(f"已清除【{filename}】缓存", "success")
            return

        self._reset_active_canvas_to_original(push_undo=True)
        self.status_label.setText(f"已清除【{filename}】本地缓存，已重置为原图！")
        self.toast.show_message(f"🧹 已清除【{filename}】缓存，重置为原图", "success")

    def _on_pages_cache_cleared(self, cleared_items: List[Dict[str, Any]]):
        """Called when user clears caches for multiple selected pages from the sidebar right-click menu."""
        if not cleared_items:
            return
        cleared_ids = {it.get("id") for it in cleared_items if it.get("id")}
        cleared_paths = {it.get("path") for it in cleared_items if it.get("path")}
        cur_id = self.current_image_data.get("id") if self.current_image_data else None
        cur_path = self.current_image_data.get("path") if self.current_image_data else None
        if self.current_image_data and (cur_id in cleared_ids or cur_path in cleared_paths):
            self._reset_active_canvas_to_original(push_undo=True)
        count = len(cleared_items)
        self.status_label.setText(f"已清除选中的 {count} 个页面缓存")
        self.toast.show_message(f"🧹 已清除选中的 {count} 个页面缓存", "success")

    def _on_canvas_clear_cache_requested(self):
        """Called when user clicks 'Clear Page Cache' from the canvas right-click menu."""
        if not self.current_image_data:
            return
        self._push_undo_snapshot("清除页面缓存")
        path = self.current_image_data.get("path", "")
        filename = os.path.basename(path) if path else "当前页"
        page_id = self.current_image_data.get("id", "")
        if path:
            from app.core.cache.cache_manager import get_cache_manager
            get_cache_manager().clear_cache(path)
        self.current_image_data["blocks"] = []
        self.current_image_data["erased_img"] = None
        self.current_image_data["translated_img"] = None
        if page_id:
            self.page_list.update_item_status(page_id, "queued", "等待中")
            item_widget = self.page_list._item_widgets.get(page_id)
            if item_widget:
                item_widget.reload_thumbnail()

        original_cv = self.current_image_data.get("original_cv")
        if original_cv is None:
            original_cv = self.current_image_data.get("img")
        if original_cv is None and path and os.path.exists(path):
            import cv2
            original_cv = safe_cv2_imread(path)
            if original_cv is not None:
                self.current_image_data["original_cv"] = original_cv
                self.current_image_data["img"] = original_cv

        self.canvas_view.set_data(
            original_cv=original_cv,
            translated_cv=None,
            erased_cv=None,
            blocks=[]
        )
        self.canvas_view.set_view_mode("original")
        if "original" in self._mode_buttons:
            self._mode_buttons["original"].setChecked(True)
        self.inspector_panel.set_blocks([])
        self._update_status_bubble_count(0)
        self.status_label.setText(f"已清除【{filename}】本地缓存，已重置为原图！")
        self.toast.show_message(f"🧹 已清除【{filename}】缓存，重置为原图", "success")

    def _on_canvas_retranslate_requested(self):
        """Called when user right-clicks on the canvas image to re-translate the current page."""
        if not self.current_image_data:
            return
        path = self.current_image_data.get("path", "")
        page_id = self.current_image_data.get("id", "")
        if path:
            from app.core.cache.cache_manager import get_cache_manager
            get_cache_manager().clear_cache(path)
        self.current_image_data["blocks"] = []
        self.current_image_data["erased_img"] = None
        self.current_image_data["translated_img"] = None
        if page_id and hasattr(self.page_list, "update_item_status"):
            self.page_list.update_item_status(page_id, "queued", "等待中")
            if hasattr(self.page_list, "_item_widgets"):
                item_widget = self.page_list._item_widgets.get(page_id)
                if item_widget:
                    item_widget.reload_thumbnail()

        original_cv = self.current_image_data.get("original_cv")
        if original_cv is None:
            original_cv = self.current_image_data.get("img")
        if original_cv is None and path and os.path.exists(path):
            import cv2
            original_cv = safe_cv2_imread(path)
            if original_cv is not None:
                self.current_image_data["original_cv"] = original_cv
                self.current_image_data["img"] = original_cv

        self.canvas_view.set_data(
            original_cv=original_cv,
            translated_cv=None,
            erased_cv=None,
            blocks=[]
        )
        self.canvas_view.set_view_mode("original")
        if "original" in self._mode_buttons:
            self._mode_buttons["original"].setChecked(True)
        self.inspector_panel.set_blocks([])

        self._start_pipeline_for_page(mode="full")

    def toggle_theme(self):
        """Toggles between dark and light themes."""
        new_theme = "light" if self._current_theme == "dark" else "dark"
        self.set_theme(new_theme)

    def set_theme(self, theme_name: str):
        """Applies theme stylesheet and updates theme button icon."""
        self._current_theme = theme_name
        if hasattr(self, "config") and hasattr(self.config, "theme"):
            if self.config.theme != theme_name:
                self.config.theme = theme_name
                try:
                    self.config.save("desktop_config.json")
                except Exception:
                    pass
        tokens = get_tokens(theme_name)
        css = build_stylesheet(tokens)
        app_inst = QApplication.instance()
        if app_inst:
            app_inst.setStyleSheet(css)
        self.setStyleSheet(css)
        self.theme_btn.setIcon(get_icon("sun" if theme_name == "dark" else "moon", color=tokens.text_secondary, size=16))
        self.theme_btn.setToolTip("切换到亮色模式" if theme_name == "dark" else "切换到暗色模式")
        self.settings_btn.setIcon(get_icon("settings", color=tokens.text_secondary, size=16))
        self.page_style_btn.setIcon(get_icon("sparkles", color=tokens.accent_primary, size=16))
        self.export_btn.setIcon(get_icon("download", color=tokens.text_secondary, size=16))
        self.batch_toolbar_btn.setIcon(get_icon("play_all", color=tokens.accent_primary, size=16))
        if hasattr(self, "retranslate_toolbar_btn"):
            self.retranslate_toolbar_btn.setIcon(get_icon("refresh", color=tokens.status_warning, size=16))
        if hasattr(self, "undo_btn"):
            self.undo_btn.setIcon(get_icon("undo", color=tokens.text_secondary, size=16))
        if hasattr(self, "redo_btn"):
            self.redo_btn.setIcon(get_icon("redo", color=tokens.text_secondary, size=14))
        if hasattr(self, "sidebar_toggle_btn"):
            self.sidebar_toggle_btn.setIcon(get_icon("sidebar_left", color=tokens.text_secondary, size=16))
        if hasattr(self, "inspector_toggle_btn"):
            self.inspector_toggle_btn.setIcon(get_icon("sidebar_right", color=tokens.text_secondary, size=16))
        if hasattr(self, "breadcrumb_label"):
            self.breadcrumb_label.setStyleSheet(
                f"font-size: 13px; font-weight: 600; color: {tokens.text_primary}; padding: 2px 6px;"
                "background: transparent; border: none;"
            )
        self.canvas_view.setBackgroundBrush(QColor(tokens.canvas_bg))
        self.canvas_view.scene.setBackgroundBrush(QColor(tokens.canvas_bg))

    # -------------------------------------------------------------------------
    # M4: Pipeline & Batch Asynchronous Execution & Export
    # -------------------------------------------------------------------------
    def _open_settings_dialog(self):
        """Opens Apple HIG system settings preference modal."""
        dialog = SettingsDialog(config=self.config, parent=self)
        if dialog.exec():
            # Synchronize source language combo if changed
            if hasattr(self, "source_lang_combo") and hasattr(self.config, "source_lang"):
                idx = self.source_lang_combo.findText(self.config.source_lang)
                if idx >= 0 and self.source_lang_combo.currentIndex() != idx:
                    self.source_lang_combo.blockSignals(True)
                    self.source_lang_combo.setCurrentIndex(idx)
                    self.source_lang_combo.blockSignals(False)

            if getattr(dialog, "re_render_all_requested", False):
                self._re_render_all_pages()
            else:
                self.toast.show_message("设置已成功保存并生效！", "success")

    def _open_page_style_dialog(self, item_data: Dict[str, Any]):
        """Opens page-specific typography modal for the given page."""
        cur_style = item_data.get("style")
        dialog = PageStyleDialog(
            item_data=item_data,
            global_style=self.config.style,
            current_page_style=cur_style,
            parent=self
        )
        if dialog.exec():
            new_style = dialog.applied_style
            item_data["style"] = new_style
            path = item_data.get("path")
            if path:
                get_cache_manager().save_page_cache(
                    path,
                    page_style=new_style,
                    clear_page_style=(new_style is None)
                )
            w_row = self.page_list._item_widgets.get(item_data.get("id"))
            if w_row and hasattr(w_row, "refresh_style_indicator"):
                w_row.refresh_style_indicator()
            self._re_render_single_page(item_data, new_style)

    def _open_current_page_style_dialog(self):
        """Opens page-specific typography modal for current canvas page."""
        if self.current_image_data and "path" in self.current_image_data:
            self._open_page_style_dialog(self.current_image_data)
        elif self.page_list.items_data:
            self._open_page_style_dialog(self.page_list.items_data[0])
        else:
            self.toast.show_message("请先载入漫画图片或选择页面！", "warning")

    def _re_render_all_pages(self):
        """
        Applies updated global typography settings with zero GUI freezing:
        1. When a page is currently active on canvas (self.current_image_data is not None):
           - Immediately re-renders the active page (< 30ms).
           - Background pages are deferred: in-memory and disk rendered caches are invalidated (< 5ms)
             and will be lazily rendered on-demand when selected or exported.
        2. When no page is active on canvas (e.g. batch headless mode):
           - Re-renders all pages in the chapter queue that have blocks.
        """
        items = self.page_list.items_data
        if not items:
            self.toast.show_message("当前列表无页面，全局文字设置已保存！", "info")
            return

        cache_mgr = get_cache_manager()

        if self.current_image_data is not None:
            # Interactive deferred mode:
            # 1. Immediately re-render current canvas page
            if self.current_image_data.get("blocks"):
                self._re_render_current_page()

            # 2. Invalidate stale rendered caches for background pages (extremely fast, < 5ms)
            current_path = self.current_image_data.get("path")
            for item in items:
                path = item.get("path")
                if not path or path == current_path:
                    continue

                if not item.get("style"):
                    item["translated_img"] = None
                    cache_mgr.invalidate_rendered_cache(path)

            self.toast.show_message("全局文字设置已生效！当前页面已即时刷新，其余页面将在查看或导出时按需渲染。", "success")
            self.status_label.setText("全局文字设置已生效（按需排版模式，零等待）")
            return

        # Headless / full batch re-render mode (no active canvas item)
        re_rendered_count = 0
        for item in items:
            path = item.get("path")
            if not path or not os.path.exists(path):
                continue

            blocks = item.get("blocks")
            if not blocks:
                cached = cache_mgr.load_page_cache(path, load_images=False)
                blocks = cached.get("blocks")
            if not blocks:
                continue

            erased_img = item.get("erased_img")
            if erased_img is None:
                cached_full = cache_mgr.load_page_cache(path, load_images=True)
                erased_img = cached_full.get("erased_img")
            if erased_img is None:
                erased_img = safe_cv2_imread(path)
            if erased_img is None:
                continue

            orig_item_cv = item.get("original_cv")
            if orig_item_cv is None and any(
                str((getattr(b, "text_color", "") if hasattr(b, "text_color") else b.get("text_color", "")) or "").upper() == "#3CE8F5"
                or not (getattr(b, "line_colors", None) if hasattr(b, "line_colors") else b.get("line_colors"))
                for b in blocks
            ):
                orig_item_cv = safe_cv2_imread(path)
            if orig_item_cv is not None:
                refresh_blocks_text_colors(orig_item_cv, blocks)

            model_blocks = [
                b if isinstance(b, TranslationBlock) else TranslationBlock.from_dict(b)
                for b in blocks
            ]
            
            effective_style = item.get("style") or self.config.style
            onoma_mode = extract_onomatopoeia_mode(effective_style)
            render_blocks, ignored_blocks = partition_render_blocks(
                model_blocks, onoma_mode, skip_interjections=extract_skip_interjections(effective_style)
            )
            if ignored_blocks and orig_item_cv is None and erased_img is not None:
                orig_item_cv = safe_cv2_imread(path)
            render_base = prepare_render_base(erased_img, orig_item_cv, render_blocks, ignored_blocks)
            try:
                rendered = self.typo_engine.render_page(render_base, render_blocks, effective_style)
                cache_mgr.save_page_cache(path, erased_img=None if cache_mgr.has_cache(path).get("erased") else erased_img, blocks=model_blocks, rendered_img=rendered)
                if len(items) <= 2:
                    item["translated_img"] = rendered
                else:
                    item["translated_img"] = None
                    item["erased_img"] = None
                re_rendered_count += 1
            except Exception as e:
                print(f"[-] Re-render page error for {path}: {e}")

        if re_rendered_count > 0:
            self.toast.show_message(f"全局文字设置已生效，已重新渲染全部 {re_rendered_count} 个页面！", "success")
            self.status_label.setText(f"排版重绘完成: 全部 {re_rendered_count} 个页面已重新渲染并保存")
        else:
            self.toast.show_message("全局设置已保存（尚未识别翻译的页面将在翻译时自动套用新排版）", "info")

    def _re_render_single_page(self, item_data: Dict[str, Any], page_style: Optional[StyleConfig]):
        """
        Re-renders only the specified page using its dedicated page style or global style.
        """
        path = item_data.get("path")
        if not path or not os.path.exists(path):
            return

        cache_mgr = get_cache_manager()
        is_current = (self.current_image_data and self.current_image_data.get("path") == path)

        # Get blocks
        blocks = None
        if is_current and self.current_image_data and self.current_image_data.get("blocks"):
            blocks = self.current_image_data["blocks"]
        elif item_data.get("blocks"):
            blocks = item_data["blocks"]
        else:
            cached = cache_mgr.load_page_cache(path, load_images=False)
            blocks = cached.get("blocks")

        # Get base image
        erased_img = None
        if is_current and self.current_image_data and self.current_image_data.get("erased_img") is not None:
            erased_img = self.current_image_data["erased_img"]
        elif item_data.get("erased_img") is not None:
            erased_img = item_data["erased_img"]
        else:
            cached_full = cache_mgr.load_page_cache(path, load_images=True)
            erased_img = cached_full.get("erased_img")

        if erased_img is None:
            erased_img = safe_cv2_imread(path)

        if not blocks:
            filename = os.path.basename(path)
            self.toast.show_message(f"页面【{filename}】排版设置已保存，将在执行翻译时生效！", "info")
            return

        if erased_img is None:
            self.toast.show_message(f"无法读取底图文件: {path}", "error")
            return

        orig_single_cv = item_data.get("original_cv")
        if orig_single_cv is None and is_current:
            orig_single_cv = getattr(self.canvas_view, "original_cv", None)
        if orig_single_cv is None:
            orig_single_cv = safe_cv2_imread(path)
        if orig_single_cv is not None:
            refresh_blocks_text_colors(orig_single_cv, blocks)

        model_blocks = [
            b if isinstance(b, TranslationBlock) else TranslationBlock.from_dict(b)
            for b in blocks
        ]
        
        style_to_use = page_style if page_style is not None else self.config.style
        onoma_mode = extract_onomatopoeia_mode(style_to_use)
        render_blocks, ignored_blocks = partition_render_blocks(
            model_blocks, onoma_mode, skip_interjections=extract_skip_interjections(style_to_use)
        )
        render_base = prepare_render_base(erased_img, orig_single_cv, render_blocks, ignored_blocks)

        try:
            rendered = self.typo_engine.render_page(render_base, render_blocks, style_to_use)
            item_data["translated_img"] = rendered
            cache_mgr.save_page_cache(path, erased_img=erased_img, blocks=model_blocks, rendered_img=rendered)

            if is_current:
                self.current_image_data["translated_img"] = rendered
                self.canvas_view.translated_cv = rendered
                self.canvas_view.set_data(
                    original_cv=self.canvas_view.original_cv,
                    translated_cv=rendered,
                    erased_cv=erased_img,
                    blocks=blocks
                )
                if self.canvas_view.view_mode in ("original", "inpainted"):
                    self.canvas_view.set_view_mode("translated")
                    if "translated" in self._mode_buttons:
                        self._mode_buttons["translated"].setChecked(True)

            filename = os.path.basename(path)
            self.toast.show_message(f"页面【{filename}】文字设置已应用并重新渲染！", "success")
            self.status_label.setText(f"单页重绘完成: 页面【{filename}】已重新渲染并保存")
        except Exception as e:
            self.toast.show_message(f"单页重排版失败: {e}", "error")

    def _on_run_clicked(self):
        """Starts single page translation or cancels active worker."""
        if self.active_worker and self.active_worker.isRunning():
            self.active_worker.cancel()
            self.status_label.setText("正在取消任务...")
            page_id = getattr(self.active_worker, "page_id", None) or getattr(self, "_active_page_id", None)
            if page_id and hasattr(self.page_list, "update_item_status"):
                self.page_list.update_item_status(page_id, "queued", "等待中")
            self.run_btn.setText("翻译单页")
            self.run_btn.setIcon(get_icon("play", color="#FFFFFF", size=13))
            return

        if self.current_image_data and "path" in self.current_image_data:
            self._start_pipeline_for_page(mode="full")
        elif self.page_list.items_data:
            self._start_batch()
        else:
            self.toast.show_message("请先拖入漫画图片或选择页面！", "warning")

    def _start_pipeline_for_page(self, mode: str = "full"):
        """Launches PipelineWorker QThread for active page."""
        if not self.current_image_data:
            self.toast.show_message("请先选择或拖入一张漫画图片！", "warning")
            return

        self._flush_pending_edits()
        get_cache_manager().flush_pending_writes(timeout=5.0)
        path = self.current_image_data.get("path")
        if not path or not os.path.exists(path):
            self.toast.show_message(f"图片路径不存在: {path}", "error")
            return

        page_id = self.current_image_data.get("id")
        self._active_page_id = page_id
        if page_id and hasattr(self.page_list, "update_item_status"):
            self.page_list.update_item_status(page_id, "processing", "处理中")

        self.run_btn.setText("取消任务")
        self.run_btn.setIcon(get_icon("trash", color="#FFFFFF", size=16))
        self.progress_bar.show()
        self.progress_bar.setValue(0)

        blocks = None if mode == "full" else self.current_image_data.get("blocks")
        erased = None if mode in ("full", "inpaint_only") else self.current_image_data.get("erased_img")

        self._retire_worker_slot("active_worker", wait_ms=200)

        from app.core.pipeline.pipeline_worker import PipelineWorker
        self.active_worker = PipelineWorker(
            image_path=path,
            config=self.config.to_dict(),
            existing_blocks=blocks,
            existing_erased=erased,
            manual_mask=self.current_image_data.get("manual_mask"),
            mode=mode,
            parent=self
        )
        self.active_worker.page_id = page_id
        self.active_worker.sig_progress.connect(self._on_pipeline_progress)
        self.active_worker.sig_step_done.connect(self._on_pipeline_step_done)
        self.active_worker.sig_finished.connect(self._on_pipeline_finished)
        self.active_worker.sig_error.connect(self._on_pipeline_error)
        self.active_worker.start()

    def _on_pipeline_progress(self, pct: int, msg: str):
        sender = self.sender()
        if sender is not None and sender not in (self.active_worker, self.block_worker):
            return
        self.progress_bar.setValue(pct)
        self.status_label.setText(f"{msg} ({pct}%)")

    def _on_pipeline_step_done(self, step_name: str, result_data: Any):
        sender = self.sender()
        if sender is not None and sender is not self.active_worker:
            return
        active_sender = sender if sender is not None else self.active_worker
        sender_path = getattr(active_sender, "image_path", None) if active_sender is not None else None
        if self.current_image_data is None or (sender_path and self.current_image_data.get("path") != sender_path):
            return
        if step_name == "ocr":
            self.current_image_data["blocks"] = result_data
            self.inspector_panel.set_blocks(result_data)
        elif step_name == "inpaint":
            self.current_image_data["erased_img"] = result_data
            self.canvas_view.erased_cv = result_data
        elif step_name == "translate":
            self.current_image_data["blocks"] = result_data
            self.inspector_panel.set_blocks(result_data)
        elif step_name == "render":
            self.current_image_data["translated_img"] = result_data
            self.canvas_view.translated_cv = result_data

    def _on_pipeline_finished(self, result: Dict[str, Any]):
        sender = self.sender()
        if sender is not None and sender is not self.active_worker:
            return
        self.run_btn.setText("翻译单页")
        self.run_btn.setIcon(get_icon("play", color="#FFFFFF", size=13))
        self.progress_bar.hide()
        self.status_label.setText("就绪 | 翻译处理完成")

        self._push_undo_snapshot("整页翻译")

        page_id = getattr(self.active_worker, "page_id", None) or getattr(self, "_active_page_id", None) or (self.current_image_data.get("id") if self.current_image_data else None)
        if page_id and hasattr(self.page_list, "update_item_status"):
            self.page_list.update_item_status(page_id, "completed", "已完成")
            if hasattr(self.page_list, "_item_widgets"):
                item_widget = self.page_list._item_widgets.get(page_id)
                if item_widget:
                    item_widget.reload_thumbnail()

        slim_result = {k: v for k, v in result.items() if k != "original_img"}
        if hasattr(self.page_list, "items_data"):
            for item in self.page_list.items_data:
                if item.get("id") == page_id:
                    item.update(slim_result)
                    break

        if self.current_image_data is not None and (not page_id or self.current_image_data.get("id") == page_id):
            self.current_image_data.update(result)
            self.canvas_view.set_data(
                original_cv=result.get("original_img"),
                translated_cv=result.get("translated_img"),
                erased_cv=result.get("erased_img"),
                blocks=result.get("blocks", [])
            )
            self.canvas_view.set_view_mode("translated")
            self.inspector_panel.set_blocks(result.get("blocks", []))
            self._update_status_bubble_count(len(result.get("blocks", [])))
            if result.get("translated_img") is None and result.get("erased_img") is not None:
                self._re_render_current_page(save_erased=True)

        self.toast.show_message("漫画翻译已成功完成！", "success")

    def _on_pipeline_error(self, err_msg: str):
        sender = self.sender()
        if sender is not None and sender is not self.active_worker:
            return
        self.run_btn.setText("翻译单页")
        self.run_btn.setIcon(get_icon("play", color="#FFFFFF", size=13))
        self.progress_bar.hide()
        self.status_label.setText(f"错误: {err_msg}")
        page_id = getattr(self.active_worker, "page_id", None) or getattr(self, "_active_page_id", None) or (self.current_image_data.get("id") if self.current_image_data else None)
        if page_id and hasattr(self.page_list, "update_item_status"):
            short_err = err_msg.strip().split("\n")[-1][:20]
            self.page_list.update_item_status(page_id, "failed", f"失败: {short_err}")
        self.toast.show_message(err_msg, "error")

    def _start_selected_batch(
        self,
        selected_items: List[Dict[str, Any]],
        force_retranslate: bool = False,
        export_dir: Optional[str] = None,
        retranslate_from_cache: bool = False,
    ):
        """Runs batch processing scoped strictly to Ctrl/Shift-selected pages."""
        if not selected_items:
            self.toast.show_message("请先在左侧列表选中要处理的页面！", "warning")
            return
        if self.active_batch_worker and self.active_batch_worker.isRunning():
            self.toast.show_message("当前正在执行批处理任务，请先等待完成或取消后再操作。", "warning")
            return
        self._start_batch(
            queue_items=list(selected_items),
            force_retranslate=force_retranslate,
            export_dir=export_dir,
            retranslate_from_cache=retranslate_from_cache,
            clear_cache_dirs=False,
        )

    def _start_batch(
        self,
        queue_items: Optional[List[Dict[str, Any]]] = None,
        force_retranslate: bool = False,
        export_dir: Optional[str] = None,
        retranslate_from_cache: bool = False,
        clear_cache_dirs: Optional[bool] = None,
    ):
        """Launches BatchWorker QThread for chapter queue."""
        self._flush_pending_edits()
        get_cache_manager().flush_pending_writes(timeout=5.0)
        if self.active_batch_worker and self.active_batch_worker.isRunning():
            self.active_batch_worker.cancel()
            if hasattr(self, "batch_pill"):
                self.batch_pill.hide()
            self.status_label.setText("正在取消批处理任务...")
            self.batch_toolbar_btn.setText("批量翻译")
            if hasattr(self, "retranslate_toolbar_btn"):
                self.retranslate_toolbar_btn.setText("全部重新翻译")
            if hasattr(self.page_list, "batch_btn"):
                self.page_list.batch_btn.setText("批量翻译")
            if hasattr(self.page_list, "retranslate_cached_btn"):
                self.page_list.retranslate_cached_btn.setText("按缓存重译")
            if hasattr(self.page_list, "retranslate_all_btn"):
                self.page_list.retranslate_all_btn.setText("全部重译")
            return

        is_subset = queue_items is not None
        items = queue_items if is_subset else self.page_list.items_data
        if not items:
            self.toast.show_message("处理队列为空，请先添加漫画页面！", "warning")
            return
        if clear_cache_dirs is None:
            clear_cache_dirs = not is_subset

        self.progress_bar.show()
        self.progress_bar.setValue(0)
        if hasattr(self, "batch_pill"):
            self.batch_pill.show()
            self.batch_pill.update_progress(0, len(items), "准备中...")
        self.batch_toolbar_btn.setText("取消批处理")
        if hasattr(self, "retranslate_toolbar_btn"):
            self.retranslate_toolbar_btn.setText("取消批处理")
        if hasattr(self.page_list, "batch_btn"):
            self.page_list.batch_btn.setText("⏹ 取消")
        if hasattr(self.page_list, "retranslate_cached_btn"):
            self.page_list.retranslate_cached_btn.setText("⏹ 取消")
        if hasattr(self.page_list, "retranslate_all_btn"):
            self.page_list.retranslate_all_btn.setText("⏹ 取消")

        # When force_retranslate is True, clear software cache only for target items
        if force_retranslate:
            cache_mgr = get_cache_manager()
            if clear_cache_dirs:
                cache_mgr.clear_caches_for_items(items)
            else:
                for it in items:
                    if it.get("path"):
                        cache_mgr.clear_cache(it["path"])

            # Reset in-memory state for target queue items
            for it in items:
                it["blocks"] = []
                it["erased_img"] = None
                it["translated_img"] = None
                if hasattr(self.page_list, "update_item_status"):
                    self.page_list.update_item_status(it.get("id"), "queued", "等待中")

            # Reset canvas view to original mode only if current active page is included in target items
            target_ids = {it.get("id") for it in items if it.get("id")}
            target_paths = {it.get("path") for it in items if it.get("path")}
            cur_id = self.current_image_data.get("id") if self.current_image_data else None
            cur_path = self.current_image_data.get("path") if self.current_image_data else None
            if self.current_image_data and (cur_id in target_ids or cur_path in target_paths):
                self._reset_active_canvas_to_original(push_undo=False)

            scope_desc = f"选中的 {len(items)} 页" if is_subset else "全量"
            self.status_label.setText(f"已清理旧缓存，正在启动{scope_desc}重新翻译...")
            self.toast.show_message(f"已清理原有缓存，开始{scope_desc}重新翻译...", "info")
        elif retranslate_from_cache:
            for it in items:
                it["translated_img"] = None
                it["blocks"] = None
                if hasattr(self.page_list, "update_item_status"):
                    self.page_list.update_item_status(it.get("id"), "processing", "待重译(缓存)")
            scope_desc = f"选中的 {len(items)} 页" if is_subset else "缓存中的识别文字"
            self.status_label.setText(f"正在基于{scope_desc}重新翻译并渲染...")
            self.toast.show_message(f"开始基于缓存直接重新翻译与排版渲染 (免重新OCR识别)...", "info")

        if export_dir:
            export_dir = os.path.abspath(export_dir)
            os.makedirs(export_dir, exist_ok=True)

        self._retire_worker_slot("active_batch_worker", wait_ms=200)

        from app.core.pipeline.batch_worker import BatchWorker
        self.active_batch_worker = BatchWorker(
            queue_items=items,
            config=self.config.to_dict(),
            export_dir=export_dir,
            force_retranslate=force_retranslate,
            retranslate_from_cache=retranslate_from_cache,
            clear_cache_dirs=clear_cache_dirs,
            parent=self
        )
        self.active_batch_worker.sig_batch_progress.connect(self._on_batch_progress)
        self.active_batch_worker.sig_item_completed.connect(self._on_batch_item_completed)
        self.active_batch_worker.sig_item_failed.connect(self._on_batch_item_failed)
        self.active_batch_worker.sig_batch_finished.connect(self._on_batch_finished)
        self.active_batch_worker.start()

    def _on_batch_progress(self, cur: int, total: int, filename: str, pct: int, msg: str):
        sender = self.sender()
        if sender is not None and sender is not self.active_batch_worker:
            return
        overall = int(((cur - 1) / total) * 100 + (pct / total))
        self.progress_bar.setValue(overall)
        self.status_label.setText(f"批处理 ({cur}/{total}): {filename} - {msg}")
        if hasattr(self, "batch_pill"):
            self.batch_pill.update_progress(cur, total, f"{filename} - {msg}")

    def _on_batch_item_completed(self, image_id: str, result: Dict[str, Any]):
        sender = self.sender()
        if sender is not None and sender is not self.active_batch_worker:
            return
        self.page_list.update_item_status(image_id, "completed", "已完成")
        if not result.get("skipped", False):
            for it in getattr(self.page_list, "items_data", []):
                if it.get("id") == image_id:
                    it["translated_img"] = None
                    it["erased_img"] = None
                    it["blocks"] = None
                    break
        # If this is the currently active page on canvas, reload immediately if batch is not actively running
        # a multi-page queue (otherwise _on_batch_finished will refresh it without stalling the worker mid-batch).
        if self.current_image_data and self.current_image_data.get("id") == image_id and not result.get("skipped", False):
            is_multi_batch_running = (
                self.active_batch_worker is not None
                and self.active_batch_worker.isRunning()
                and len(getattr(self.active_batch_worker, "queue_items", []) or []) > 1
            )
            if not is_multi_batch_running:
                self._on_page_selected(self.current_image_data)

    def _on_batch_item_failed(self, image_id: str, error_msg: str):
        sender = self.sender()
        if sender is not None and sender is not self.active_batch_worker:
            return
        short_err = error_msg.strip().split("\n")[-1][:20]
        self.page_list.update_item_status(image_id, "failed", f"失败: {short_err}")

    def _on_batch_finished(self, success_count: int, fail_count: int):
        sender = self.sender()
        if sender is not None and sender is not self.active_batch_worker:
            return
        self.progress_bar.hide()
        if hasattr(self, "batch_pill"):
            self.batch_pill.show_finished(success_count, fail_count)
        self.batch_toolbar_btn.setText("批量翻译")
        if hasattr(self, "retranslate_toolbar_btn"):
            self.retranslate_toolbar_btn.setText("全部重新翻译")
        if hasattr(self.page_list, "batch_btn"):
            self.page_list.batch_btn.setText("批量翻译")
        if hasattr(self.page_list, "retranslate_cached_btn"):
            self.page_list.retranslate_cached_btn.setText("按缓存重译")
        if hasattr(self.page_list, "retranslate_all_btn"):
            self.page_list.retranslate_all_btn.setText("全部重译")
        self.status_label.setText(f"批处理完成: {success_count} 成功, {fail_count} 失败")
        self.toast.show_message(f"批处理完成: {success_count} 成功, {fail_count} 失败", "success" if fail_count == 0 else "warning")

        # Automatically refresh current canvas page if it now has translation results
        if self.current_image_data:
            self._on_page_selected(self.current_image_data)

    def _flush_pending_edits(self):
        """Flushes any debounced re-render or unsaved block metadata before export/switch/exit."""
        if hasattr(self, "_rerender_timer") and self._rerender_timer.isActive():
            self._rerender_timer.stop()
            self._re_render_current_page()
        elif self.current_image_data and self.current_image_data.pop("_dirty_blocks", False):
            path = self.current_image_data.get("path")
            blocks = self.current_image_data.get("blocks")
            if path and blocks is not None:
                try:
                    get_cache_manager().save_page_cache(
                        path,
                        blocks=blocks,
                        page_style=self.current_image_data.get("style"),
                    )
                except Exception:
                    pass

    def _export_current_page(self):
        """Exports currently active translated manga page to high-res PNG/JPG/WebP/PDF."""
        self._flush_pending_edits()

        if not self.current_image_data:
            self.toast.show_message("当前页面尚未翻译，无法导出！", "warning")
            return

        # Lazy on-demand rendering if translated image not yet rendered
        if self.canvas_view.translated_cv is None:
            if self.current_image_data.get("blocks"):
                self._re_render_current_page()

        if self.canvas_view.translated_cv is None:
            self.toast.show_message("当前页面尚未翻译，无法导出！", "warning")
            return

        compressed = bool(getattr(self.config.style, "export_compressed", False))
        if compressed:
            default_name = "manga_page_translated.webp"
            file_filter = "WebP Image (*.webp);;PDF Document (*.pdf);;PNG Image (*.png);;JPEG Image (*.jpg)"
        else:
            default_name = "manga_page_translated.png"
            file_filter = "PNG Image (*.png);;JPEG Image (*.jpg);;WebP Image (*.webp);;PDF Document (*.pdf)"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出当前已翻译页面",
            default_name,
            file_filter,
        )
        if not file_path:
            return

        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            success = MangaExporter.export_single_image_pdf(self.canvas_view.translated_cv, file_path)
        else:
            _, fmt = MangaExporter.resolve_export_format(file_path, compressed=False)
            success = MangaExporter.export_single_image(
                self.canvas_view.translated_cv,
                file_path,
                fmt=fmt,
                compressed=compressed
            )

        if success:
            self.toast.show_message(f"成功导出页面至: {os.path.basename(file_path)}", "success")
        else:
            self.toast.show_message("页面导出失败，请检查写入权限。", "error")

    def _export_selected_pages(self, selected_items: List[Dict[str, Any]]):
        """Batch exports only the Ctrl/Shift-selected pages to an output folder."""
        if not selected_items:
            self.toast.show_message("请先选中要导出的页面！", "warning")
            return
        if self.active_batch_worker and self.active_batch_worker.isRunning():
            self.toast.show_message("当前正在执行批处理任务，请先等待完成或取消后再操作。", "warning")
            return

        self._flush_pending_edits()
        get_cache_manager().flush_pending_writes(timeout=5.0)

        default_dir = getattr(self.config, "export_dir", "") or os.path.join(os.getcwd(), "exported_chapter")
        chosen_dir = QFileDialog.getExistingDirectory(
            self,
            f"选择选中 {len(selected_items)} 个页面的导出目录",
            default_dir,
        )
        if not chosen_dir:
            return

        self.toast.show_message(f"开始批量导出选中的 {len(selected_items)} 个页面至: {os.path.basename(chosen_dir)}", "info")
        self._start_batch(
            queue_items=list(selected_items),
            force_retranslate=False,
            export_dir=chosen_dir,
            clear_cache_dirs=False,
        )

    def _export_all_pages(self):
        """Batch exports all pages to an output folder with on-the-fly rendering."""
        self._flush_pending_edits()
        get_cache_manager().flush_pending_writes(timeout=5.0)

        items = self.page_list.items_data
        if not items:
            self.toast.show_message("当前列表无页面，无法执行批量导出！", "warning")
            return

        default_dir = getattr(self.config, "export_dir", "") or os.path.join(os.getcwd(), "exported_chapter")
        chosen_dir = QFileDialog.getExistingDirectory(
            self,
            "选择全本漫画导出目录",
            default_dir
        )
        if not chosen_dir:
            return

        self.toast.show_message(f"开始批量导出至: {os.path.basename(chosen_dir)}", "info")
        self._start_batch(force_retranslate=False, export_dir=chosen_dir)

    def _export_chapter_pdf(self):
        """Exports all translated pages in the chapter into a single multi-page PDF."""
        self._export_chapter_archive("pdf")

    def _export_chapter_zip(self):
        """Exports all translated pages in the chapter into a ZIP archive."""
        self._export_chapter_archive("zip")

    def _export_chapter_archive(self, fmt: str):
        self._flush_pending_edits()
        get_cache_manager().flush_pending_writes(timeout=5.0)

        items = [dict(it) for it in self.page_list.items_data]
        if not items:
            self.toast.show_message("当前列表无页面，无法执行整话导出！", "warning")
            return

        active_arch = getattr(self, "active_archive_worker", None)
        if active_arch is not None and active_arch.isRunning():
            self.toast.show_message("正在执行整话导出任务，请稍候...", "info")
            return

        if fmt == "pdf":
            title, default_name, filt = "导出整话为 PDF", "translated_chapter.pdf", "PDF Document (*.pdf)"
        else:
            title, default_name, filt = "导出整话为 ZIP 压缩包", "translated_chapter.zip", "ZIP Archive (*.zip)"

        output_path, _ = QFileDialog.getSaveFileName(self, title, default_name, filt)
        if not output_path:
            return

        cfg_dict = self.config.to_dict()
        self.progress_bar.show()
        self.progress_bar.setValue(0)
        self.status_label.setText(f"正在准备导出整话 ({fmt.upper()})...")

        self._retire_worker_slot("active_archive_worker", wait_ms=200)

        worker = _ChapterArchiveExportWorker(items, cfg_dict, output_path, fmt, parent=self)
        worker.sig_progress.connect(lambda pct, msg: (
            self.progress_bar.setValue(pct),
            self.status_label.setText(msg),
        ))
        worker.sig_finished.connect(self._on_chapter_archive_finished)
        self.active_archive_worker = worker
        worker.start()

    def _on_chapter_archive_finished(self, ok: bool, msg: str):
        sender = self.sender()
        if sender is not None and sender is not self.active_archive_worker:
            return
        self.progress_bar.hide()
        self.status_label.setText("就绪" if ok else f"导出失败: {msg}")
        self.toast.show_message(msg, "success" if ok else "warning")

    # -------------------------------------------------------------------------
    # Undo / Redo Architecture (Ctrl+Z / Ctrl+Y)
    # -------------------------------------------------------------------------
    def _take_current_snapshot(self, description: str = "操作") -> Optional[PageSnapshot]:
        if not self.current_image_data:
            return None
        path = self.current_image_data.get("path", "")
        blocks = self.current_image_data.get("blocks", [])
        erased_img = self.current_image_data.get("erased_img")
        if erased_img is None:
            erased_img = getattr(self.canvas_view, "erased_cv", None)
        if erased_img is None and path:
            try:
                erased_img = get_cache_manager().load_page_cache(
                    path, load_images=True, load_erased=True, load_rendered=False
                ).get("erased_img")
                if erased_img is not None:
                    self.current_image_data["erased_img"] = erased_img
            except Exception:
                pass
        style = self.current_image_data.get("style")
        return PageSnapshot.create(
            page_path=path,
            blocks=blocks,
            erased_img=erased_img,
            style=style,
            description=description,
            copy_erased=False,
        )

    def _push_undo_snapshot(self, description: str = "操作"):
        snap = self._take_current_snapshot(description)
        if snap:
            self.undo_manager.push(snap)
            self._update_undo_redo_ui()

    def _handle_undo_shortcut(self):
        """Intelligent undo: delegates to focused text input if it has local edits, otherwise undoes page operation."""
        focus_w = QApplication.focusWidget()
        if isinstance(focus_w, (QTextEdit, QPlainTextEdit, QLineEdit)):
            doc = getattr(focus_w, "document", lambda: None)()
            if doc and hasattr(doc, "isUndoAvailable") and doc.isUndoAvailable():
                focus_w.undo()
                return
            elif hasattr(focus_w, "isUndoAvailable") and focus_w.isUndoAvailable():
                focus_w.undo()
                return
        self._undo()

    def _handle_redo_shortcut(self):
        """Intelligent redo: delegates to focused text input if it has local edits, otherwise redoes page operation."""
        focus_w = QApplication.focusWidget()
        if isinstance(focus_w, (QTextEdit, QPlainTextEdit, QLineEdit)):
            doc = getattr(focus_w, "document", lambda: None)()
            if doc and hasattr(doc, "isRedoAvailable") and doc.isRedoAvailable():
                focus_w.redo()
                return
            elif hasattr(focus_w, "isRedoAvailable") and focus_w.isRedoAvailable():
                focus_w.redo()
                return
        self._redo()

    def _undo(self):
        """Reverts the last page operation."""
        if not self.undo_manager.can_undo():
            self.toast.show_message("已是最初状态，无法继续撤销", "info")
            return

        current_snap = self._take_current_snapshot("当前状态")
        if not current_snap:
            return

        target_snap = self.undo_manager.undo(current_snap)
        if not target_snap:
            return

        self._restore_snapshot(target_snap)
        self._update_undo_redo_ui()
        self.toast.show_message(f"↩️ 已撤销: {target_snap.description}", "info")
        self.status_label.setText(f"就绪 | 已撤销: {target_snap.description}")

    def _redo(self):
        """Reapplies the previously undone page operation."""
        if not self.undo_manager.can_redo():
            self.toast.show_message("已是最新状态，无法继续重做", "info")
            return

        current_snap = self._take_current_snapshot("当前状态")
        if not current_snap:
            return

        target_snap = self.undo_manager.redo(current_snap)
        if not target_snap:
            return

        self._restore_snapshot(target_snap)
        self._update_undo_redo_ui()
        self.toast.show_message(f"↪️ 已重做: {target_snap.description}", "info")
        self.status_label.setText(f"就绪 | 已重做: {target_snap.description}")

    def _restore_snapshot(self, snapshot: PageSnapshot):
        """Restores application canvas and inspector state from a PageSnapshot."""
        # 1. Switch to the target page if different from currently displayed page
        if snapshot.page_path:
            if not self.current_image_data or self.current_image_data.get("path") != snapshot.page_path:
                for item in self.page_list.items_data:
                    if item.get("path") == snapshot.page_path:
                        self._on_page_selected(item)
                        break

        if not self.current_image_data:
            return

        # 2. Restore blocks, erased background, and style
        restored_blocks = [copy.deepcopy(b) for b in snapshot.blocks]
        self.current_image_data["blocks"] = restored_blocks
        if snapshot.erased_img is not None:
            self.current_image_data["erased_img"] = snapshot.erased_img
            self.canvas_view.erased_cv = snapshot.erased_img
        if snapshot.style is not None:
            self.current_image_data["style"] = snapshot.style

        # 3. Synchronize canvas viewport
        self.canvas_view.set_data(
            original_cv=self.canvas_view.original_cv,
            translated_cv=self.canvas_view.translated_cv,
            erased_cv=self.current_image_data.get("erased_img"),
            blocks=restored_blocks
        )

        # 4. Synchronize inspector panel
        self.inspector_panel.set_blocks(restored_blocks)
        self._update_status_bubble_count(len(restored_blocks))

        # 5-6. Coalesced async persistence + re-render typography onto canvas
        self._re_render_current_page(
            async_cache_save=True,
            save_erased=(snapshot.erased_img is not None),
        )

    def _update_undo_redo_ui(self):
        """Synchronizes toolbar buttons state and tooltips with undo/redo stack availability."""
        can_u = self.undo_manager.can_undo()
        can_r = self.undo_manager.can_redo()
        if hasattr(self, "undo_btn"):
            self.undo_btn.setEnabled(can_u)
            desc_u = self.undo_manager.get_undo_description()
            self.undo_btn.setToolTip(f"撤销: {desc_u} (Ctrl+Z)" if desc_u else "撤销 (Ctrl+Z)")
        if hasattr(self, "redo_btn"):
            self.redo_btn.setEnabled(can_r)
            desc_r = self.undo_manager.get_redo_description()
            self.redo_btn.setToolTip(f"重做: {desc_r} (Ctrl+Y / Ctrl+Shift+Z)" if desc_r else "重做 (Ctrl+Y)")

    def _save_workspace_session(self):
        """Persists the current page list and active page path so restarting the software restores the workspace."""
        try:
            import json
            items = getattr(self.page_list, "items_data", [])
            paths = [
                it.get("path") for it in items
                if it.get("path") and os.path.exists(it.get("path"))
                and not any(it.get("path", "").startswith(td) for td in getattr(self.page_list, "_temp_archive_dirs", []))
            ]
            from app.core.config import resolve_app_path
            active_path = self.current_image_data.get("path") if self.current_image_data else None
            session_file = resolve_app_path(".amt_last_session.json")
            with open(session_file, "w", encoding="utf-8") as f:
                json.dump({"paths": paths, "active_path": active_path}, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def restore_last_session(self):
        """Restores the last opened image list, active page, and cached modifications on software startup."""
        try:
            import json
            from app.core.config import resolve_app_path
            session_file = resolve_app_path(".amt_last_session.json")
            if not os.path.exists(session_file):
                return
            with open(session_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw_paths = data.get("paths") or []
            valid_paths = [p for p in raw_paths if p and os.path.exists(p)]
            if not valid_paths:
                return
            active_path = data.get("active_path")

            def _on_session_restored(_added: int):
                if self.page_list.items_data:
                    self.drop_zone.set_compact(True)
                    if self.current_image_data is not None:
                        return
                    target_idx = 0
                    if active_path:
                        for idx, it in enumerate(self.page_list.items_data):
                            if it.get("path") == active_path:
                                target_idx = idx
                                break
                    if self.page_list.list_widget.currentRow() != target_idx:
                        self.page_list.list_widget.setCurrentRow(target_idx)
                    else:
                        self._on_page_selected(self.page_list.items_data[target_idx])

            self.page_list.add_paths_async(
                valid_paths, on_finished=_on_session_restored, auto_select_first=False
            )
        except Exception:
            pass

    def _retire_worker_slot(self, worker_attr: str, wait_ms: int = 200) -> None:
        """Cancels, disconnects UI signals, and safely retires/detaches a QThread slot."""
        worker = getattr(self, worker_attr, None)
        if worker is None:
            return
        setattr(self, worker_attr, None)
        signal_names = (
            "sig_progress", "sig_step_done", "sig_finished", "sig_error",
            "sig_completed", "sig_batch_progress", "sig_item_completed",
            "sig_item_failed", "sig_batch_finished",
        )
        signals = tuple(getattr(worker, s) for s in signal_names if hasattr(worker, s))
        from app.core.hardware import retire_qthread
        retire_qthread(worker, wait_ms=wait_ms, signals=signals)

    def closeEvent(self, event):
        """Flushes any pending modifications to disk cache, saves session state, stops workers, and reclaims memory on exit."""
        try:
            self._flush_pending_edits()
            get_cache_manager().flush_pending_writes(timeout=5.0)
        except Exception:
            pass

        self._save_workspace_session()

        for worker_attr in ("active_worker", "active_batch_worker", "active_archive_worker", "block_worker"):
            try:
                self._retire_worker_slot(worker_attr, wait_ms=1500)
            except Exception:
                pass

        try:
            from app.ui.widgets.thumbnail_loader import AsyncThumbnailManager
            if AsyncThumbnailManager._instance is not None:
                AsyncThumbnailManager._instance.shutdown(wait_ms=1000)
        except Exception:
            pass

        try:
            if hasattr(self, "page_list") and hasattr(self.page_list, "cleanup_temp_dirs"):
                self.page_list.cleanup_temp_dirs()
        except Exception:
            pass

        try:
            from app.core.hardware import cleanup_gpu_memory
            cleanup_gpu_memory(trim_ram=True)
        except Exception:
            pass

        super().closeEvent(event)

