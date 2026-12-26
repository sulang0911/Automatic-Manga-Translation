"""
app/core/translation/manager.py
Translation Manager: Provider Registry, Switcher, Credential Store, and Diagnostic Ping.
"""
from typing import Dict, Type, Optional, List, Any, Callable, Union
import re
import numpy as np

from app.core.models import TranslationBlock
from app.core.translation.base import (
    BaseTranslationProvider, ProviderConfig,
    TranslationContext, DiagnosticResult, TranslationError
)
from app.core.translation.deepseek_provider import DeepSeekProvider
from app.core.translation.openai_provider import OpenAIProvider
from app.core.translation.gemini_provider import GeminiProvider
from app.core.translation.antigravity_provider import AntigravityGeminiProvider
from app.core.translation.custom_provider import CustomOpenAIProvider


class TranslationManager:
    SUPPORTS_PAGE_BATCHING = True
    _instance: Optional['TranslationManager'] = None
    _providers: Dict[str, Type[BaseTranslationProvider]] = {}

    def __init__(self):
        self._provider_instances: Dict[str, BaseTranslationProvider] = {}
        self._credentials: Dict[str, ProviderConfig] = {}
        self._active_provider_name: str = "deepseek"
        self._chapter_context: TranslationContext = TranslationContext()
        self._ensure_default_providers()

    def _ensure_default_providers(self):
        if not self._providers:
            self._providers["deepseek"] = DeepSeekProvider
            self._providers["openai"] = OpenAIProvider
            self._providers["gemini"] = GeminiProvider
            self._providers["antigravity"] = AntigravityGeminiProvider
            self._providers["antigravity_gemini"] = AntigravityGeminiProvider
            self._providers["custom"] = CustomOpenAIProvider
        elif "antigravity" not in self._providers:
            self._providers["antigravity"] = AntigravityGeminiProvider
            self._providers["antigravity_gemini"] = AntigravityGeminiProvider

    @classmethod
    def get_instance(cls) -> 'TranslationManager':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def register_provider(cls, name: str, provider_cls: Type[BaseTranslationProvider]):
        cls._providers[name.lower()] = provider_cls

    @classmethod
    def get_registered_providers(cls) -> List[str]:
        if not cls._providers:
            cls._providers["deepseek"] = DeepSeekProvider
            cls._providers["openai"] = OpenAIProvider
            cls._providers["gemini"] = GeminiProvider
            cls._providers["antigravity"] = AntigravityGeminiProvider
            cls._providers["custom"] = CustomOpenAIProvider
        elif "antigravity" not in cls._providers:
            cls._providers["antigravity"] = AntigravityGeminiProvider
        return list(cls._providers.keys())

    @staticmethod
    def _normalize_provider_name(name: str) -> str:
        name_key = (name or "deepseek").strip().lower()
        if "antigravity" in name_key:
            return "antigravity"
        return name_key

    def set_active_provider(self, name: str, config: Optional[ProviderConfig] = None):
        self._ensure_default_providers()
        name_key = self._normalize_provider_name(name)
        if name_key not in self._providers:
            raise ValueError(f"Provider '{name}' is not registered. Available: {self.get_registered_providers()}")

        self._active_provider_name = name_key
        if config is not None:
            config.provider_name = name_key
            self._credentials[name_key] = config
            self._provider_instances.pop(name_key, None)

    def get_active_provider(self) -> BaseTranslationProvider:
        self._ensure_default_providers()
        name = self._active_provider_name
        if name not in self._provider_instances:
            provider_cls = self._providers[name]
            config = self._credentials.get(name, ProviderConfig(provider_name=name))
            self._provider_instances[name] = provider_cls(config)
        return self._provider_instances[name]

    def update_credentials(self, provider_name: str, **kwargs):
        name_key = self._normalize_provider_name(provider_name)
        current_cfg = self._credentials.get(name_key, ProviderConfig(provider_name=name_key))
        for k, v in kwargs.items():
            if hasattr(current_cfg, k):
                setattr(current_cfg, k, v)
        self._credentials[name_key] = current_cfg
        self._provider_instances.pop(name_key, None)

    def get_credentials(self, provider_name: str) -> Optional[ProviderConfig]:
        return self._credentials.get(self._normalize_provider_name(provider_name))

    def test_connection(
        self,
        provider_name: Optional[str] = None,
        config: Optional[ProviderConfig] = None
    ) -> DiagnosticResult:
        """Executes diagnostic ping to test provider connectivity, model status, and latency."""
        self._ensure_default_providers()
        name = self._normalize_provider_name(provider_name or self._active_provider_name)
        if name not in self._providers:
            return DiagnosticResult(
                success=False, provider=name, model="", latency_ms=0,
                message=f"未注册的服务提供商: {name}", suggested_action="请选择支持的服务提供商"
            )

        provider_cls = self._providers[name]
        cfg = config or self._credentials.get(name, ProviderConfig(provider_name=name))
        provider_inst = provider_cls(cfg)
        return provider_inst.test_connection()

    def translate(
        self,
        blocks: List[Union[TranslationBlock, Dict[str, Any]]],
        image: Optional[np.ndarray] = None,
        mode: str = "text",
        source_lang: str = "自动识别",
        target_lang: str = "简体中文",
        progress_callback: Optional[Callable[[int, str], None]] = None,
        onomatopoeia_mode: str = "normal",
        skip_interjections: bool = False,
        skip_in_scene_props: bool = True,
    ) -> List[Any]:
        """Unified translation entry point with format conversion and fallback handling."""
        provider = self.get_active_provider()

        # Handle empty blocks
        if not blocks and mode != "vision":
            return []

        # Convert input items to TranslationBlock instances for uniform internal handling
        is_dict_input = isinstance(blocks[0], dict) if blocks else False
        tb_blocks: List[TranslationBlock] = []
        for b in blocks:
            if isinstance(b, TranslationBlock):
                tb_blocks.append(b)
            elif isinstance(b, dict):
                tb_blocks.append(TranslationBlock.from_dict(b))

        # Determine reading order mode based on context or source_lang
        reading_mode = "manga_rtl"
        if self._chapter_context and self._chapter_context.reading_direction:
            rd = self._chapter_context.reading_direction.lower()
            if rd in ("ltr", "western_ltr"):
                reading_mode = "western_ltr"
            elif rd in ("ttb", "webtoon_ttb", "vertical"):
                reading_mode = "webtoon_ttb"
            elif rd in ("rtl", "manga_rtl"):
                reading_mode = "manga_rtl"
        elif source_lang:
            from app.core.translation.prompt_templates import normalize_source_lang
            norm_lang = normalize_source_lang(source_lang)
            if norm_lang == "en":
                reading_mode = "western_ltr"
            elif norm_lang == "ko":
                reading_mode = "webtoon_ttb"

        # Ensure sequential reading order to guarantee dialogue continuity for LLM
        has_reading_order = any(b.reading_order > 0 for b in tb_blocks)
        if has_reading_order:
            x_mult = 1 if reading_mode == "western_ltr" else -1
            tb_blocks.sort(key=lambda b: (b.reading_order if b.reading_order > 0 else 9999, x_mult * b.xmin, b.ymin))
        elif len(tb_blocks) > 1 and mode != "vision":
            try:
                from app.core.ocr.reading_order import sort_reading_order
                tb_blocks = sort_reading_order(tb_blocks, mode=reading_mode)
            except Exception:
                pass

        # Separate blocks with actual text (and non-ignored onomatopoeia / interjections / in-scene props) from skipped blocks
        from app.core.pipeline.utils import (
            detect_in_scene_prop_block_indices,
            is_block_ignored_interjection,
            is_block_ignored_onomatopoeia,
        )
        prop_indices = detect_in_scene_prop_block_indices(tb_blocks) if skip_in_scene_props else set()
        active_blocks: List[TranslationBlock] = []
        for idx, b in enumerate(tb_blocks):
            if (
                idx in prop_indices
                or not (b.original_text and b.original_text.strip())
                or is_block_ignored_onomatopoeia(b, onomatopoeia_mode)
                or is_block_ignored_interjection(b, skip_interjections)
            ):
                b.translated_text = ""
            else:
                active_blocks.append(b)

        def _finalize_blocks(result_blocks: List[TranslationBlock]) -> List[Any]:
            from app.core.pipeline.utils import post_process_translated_text
            for idx, rb in enumerate(result_blocks):
                if idx in prop_indices or is_block_ignored_onomatopoeia(rb, onomatopoeia_mode) or is_block_ignored_interjection(rb, skip_interjections):
                    rb.translated_text = ""
                elif rb.translated_text:
                    rb.translated_text = post_process_translated_text(
                        rb.translated_text, rb.original_text or "", target_lang=target_lang
                    )
            self._record_recent_history(result_blocks)
            return [b.to_dict() for b in result_blocks] if is_dict_input else result_blocks

        if not active_blocks and mode != "vision":
            return _finalize_blocks(tb_blocks)

        # Local demonstration mode when API key is empty on non-local remote providers
        ep_lower = (getattr(provider.config, "endpoint", "") or "").lower()
        is_local_or_custom = (
            getattr(provider.config, "provider_name", "") in ("custom", "antigravity")
            or "127.0.0.1" in ep_lower
            or "localhost" in ep_lower
        )
        if not provider.config.api_key and not is_local_or_custom:
            if progress_callback:
                progress_callback(50, "未检测到 API Key，正在运行本地演示翻译模式...")
            for b in active_blocks:
                if not b.translated_text:
                    b.translated_text = f"【译】{b.original_text}"
            return _finalize_blocks(tb_blocks)

        # Vision mode fallback if requested and supported
        if mode == "vision" and provider.supports_vision() and image is not None:
            import cv2
            _, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            translated_tb = provider.translate_vision(
                buf.tobytes(), target_lang=target_lang, source_lang=source_lang,
                progress_callback=progress_callback
            )
            return _finalize_blocks(translated_tb)

        # Standard text translation mode (with automatic chunking for large page sets)
        CHUNK_SIZE = 25
        if len(active_blocks) > CHUNK_SIZE:
            total_active = len(active_blocks)
            for i in range(0, total_active, CHUNK_SIZE):
                chunk = active_blocks[i:i + CHUNK_SIZE]
                chunk_start_pct = int(20 + 75 * (i / total_active))
                chunk_end_pct = int(20 + 75 * (min(i + CHUNK_SIZE, total_active) / total_active))

                def make_chunk_cb(c_start: int, c_end: int, c_from: int, c_to: int):
                    def cb(pct: int, msg: str):
                        if progress_callback:
                            scaled = int(c_start + (c_end - c_start) * (pct / 100.0))
                            progress_callback(
                                min(98, max(1, scaled)),
                                f"[{c_from}-{c_to}/{total_active}] {msg}"
                            )
                    return cb

                chunk_cb = make_chunk_cb(chunk_start_pct, chunk_end_pct, i + 1, min(i + CHUNK_SIZE, total_active))

                # Build context for this chunk carrying narrative continuity from preceding chunks
                chunk_context = TranslationContext(
                    glossary=self._chapter_context.glossary,
                    character_notes=self._chapter_context.character_notes,
                    previous_summary=self._chapter_context.previous_summary,
                    reading_direction=self._chapter_context.reading_direction
                )
                if i > 0:
                    prev_dialogues = "\n".join(
                        f"- [{b.id}] 原文: {b.original_text} => 译文: {b.translated_text}"
                        for b in active_blocks[max(0, i - 3):i]
                        if b.translated_text
                    )
                    if prev_dialogues:
                        prefix = (chunk_context.previous_summary + "\n") if chunk_context.previous_summary else ""
                        chunk_context.previous_summary = f"{prefix}Previous dialogue context:\n{prev_dialogues}"

                provider.translate_text_blocks(
                    chunk,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    context=chunk_context,
                    progress_callback=chunk_cb
                )
            if progress_callback:
                progress_callback(100, f"所有 {len(active_blocks)} 个文本气泡翻译完成")
        else:
            rolling_hist = list(getattr(self._chapter_context, "recent_history", None) or [])
            page_ctx = TranslationContext(
                glossary=self._chapter_context.glossary,
                character_notes=self._chapter_context.character_notes,
                previous_summary=self._build_rolling_summary(
                    self._chapter_context.previous_summary, rolling_hist
                ),
                reading_direction=self._chapter_context.reading_direction,
                page_boundaries=None,
                recent_history=rolling_hist,
            )
            provider.translate_text_blocks(
                active_blocks,
                source_lang=source_lang,
                target_lang=target_lang,
                context=page_ctx,
                progress_callback=progress_callback
            )
            self._repair_untranslated_blocks(
                provider, active_blocks, source_lang, target_lang, page_ctx
            )

        return _finalize_blocks(tb_blocks)

    _ALLOWED_EN_IN_ZH = frozenset({
        "OK", "NG", "NO", "YES", "OMG", "DIY", "GPS", "SNS", "DVD", "NHK",
        "LINE", "CLUB", "ANGEL", "MAIL", "PIXIV", "FANZA", "TWITTER", "SOWING",
        "XBOX", "GAME", "PLAY", "STAGE", "PART", "VOL", "END", "EXTRA", "BONUS",
        "VIP", "DQN", "SM", "JK", "JS", "JC", "OL", "BL", "GL", "COS", "BGM",
        "APP", "WEB", "PDF", "PNG", "JPG", "HTTP", "HTTPS", "COM", "NET",
    })
    _AUTO_GLOSSARY_EN_STOP = frozenset({
        "THE", "AND", "YOU", "THAT", "THIS", "WHAT", "WITH", "FOR", "HAVE", "ARE",
        "NOT", "BUT", "YOUR", "FROM", "JUST", "LIKE", "CAN", "ALL", "WAS", "HER",
        "SHE", "HIM", "HIS", "OUT", "GET", "ONE", "NOW", "HOW", "TOO", "LET", "WHO",
        "THEY", "THEM", "THERE", "HERE", "ABOUT", "WOULD", "COULD", "SHOULD", "RIGHT",
        "KNOW", "THINK", "WANT", "GOING", "REALLY", "MORE", "STILL", "EVEN", "ONLY",
        "BEEN", "WERE", "INTO", "OVER", "DOWN", "BACK", "GOOD", "WELL", "COME", "LOOK",
        "MAKE", "TAKE", "TIME", "SEE", "WAY", "FEEL", "MUCH", "VERY", "LITTLE", "WAIT",
        "STOP", "PLEASE", "SORRY", "THANK", "THANKS", "OKAY", "SURE", "MAYBE", "NEVER",
        "ALWAYS", "BECAUSE", "BEFORE", "AFTER", "WHILE", "AGAIN", "ALREADY", "MOM",
        "MOTHER", "FATHER", "SISTER", "BROTHER", "MISTER", "CAPTAIN", "SENSEI", "CLUB",
        "SCHOOL", "TEAM", "GUYS", "GIRL", "GIRLS", "WOMAN", "BOYS", "TODAY", "TONIGHT",
        "TOMORROW", "YESTERDAY", "SEX", "CUM", "COCK", "PUSSY", "ASS", "FUCK", "SHIT",
        "DAMN", "HELL", "HEY", "YEAH", "YES", "NO", "OH", "AH", "UGH", "HUH", "WHAT",
        "WHY", "WHEN", "WHERE", "AFTERWORD", "END", "PAGE", "CHAPTER", "STAGE",
    })
    _AUTO_GLOSSARY_JA_SMALL_START = frozenset("ぁぃぅぇぉっゃゅょゎーァィゥェォッャュョヮヵヶ")
    _AUTO_GLOSSARY_JA_STOP = frozenset({
        # Kinship / honorific common nouns (with or without お/ご)
        "お兄", "お姉", "おじ", "おば", "おじい", "おばあ", "お嬢", "お姫", "お客", "お母", "お父",
        "おかあ", "おとう", "おにい", "おねえ", "ご主人", "主人", "お医者", "医者", "お巡り",
        "お隣", "お嫁", "お婿", "お猿", "お前", "お宅", "兄貴", "姉貴", "姉御", "旦那", "奥様",
        # Roles / titles / common nouns
        "先生", "先輩", "後輩", "担任", "同級", "級友", "生徒", "友達", "仲間", "彼女", "彼氏",
        "恋人", "子供", "大人", "人間", "家族", "両親", "親戚", "近所", "新妻", "人妻", "主婦",
        "幼馴染", "貴族", "女王", "王子", "王女", "姫君", "騎士", "勇者", "魔王", "魔女", "妖精",
        "天使", "悪魔", "神様", "王様", "姫様", "幽霊", "編集", "大家", "警察", "警官", "師匠",
        "監督", "変態", "痴漢", "メイド", "執事", "サンタ", "ママ", "パパ", "センパイ", "センセイ",
        "オジ", "オバ", "オニイ", "オネエ", "オカア", "オトウ", "ボク", "オレ", "キミ", "アナタ",
        "アンタ", "ミナ", "ミンナ",
        # Common occupations / roles / generic address forms (non-proper-nouns)
        "運転手", "助手", "選手", "歌手", "店員", "配達", "宅配", "患者", "看護",
        "看護師", "看護婦", "整体", "整体師", "施術", "施術師", "美容師", "理容師",
        "刑事", "探偵", "弁護士", "検事", "秘書", "受付", "案内", "係員", "警備",
        "警備員", "守衛", "管理人", "家政婦", "女中", "仲居", "板前", "大将", "女将",
        "店主", "宿主", "隣人", "相棒", "同僚", "部下", "上司", "新人", "バイト",
        "パート", "マスター", "オーナー", "ガキ", "坊主", "小僧", "おっ", "おっさん",
        "おばさん", "おじさん", "兄ちゃん", "姉ちゃん", "坊ちゃん", "お嬢ちゃん",
        "赤ちゃん", "赤ん坊", "相手", "本人", "犯人", "証人", "依頼人", "神父",
        "シスター", "牧師", "僧侶", "巫女", "神官", "冒険", "商人", "鍛冶", "宿屋",
        "ウェイトレス", "ウエイトレス", "バーテン", "ホスト", "博士", "客",
        # Common hiragana non-names & false-splits (e.g. たくさん, みなさん, しもべさん)
        "たく", "みな", "みんな", "だれ", "だれか", "なにか", "しもべ", "あなた", "あんた",
        "わたし", "あたし", "きみ", "ぼく", "おれ", "うち", "じぶん", "ひと", "ほんと", "ちょっと",
        "もっと", "ずっと", "やっぱ", "だって", "だけど", "けれど", "だから", "それで", "じゃあ",
        "ほら", "ねえ", "おい", "あの", "この", "その", "どの", "いま", "あと", "まえ", "まだ",
        "もう", "すぐ", "なに", "なん", "どこ", "いつ", "どう", "そう", "よう", "ない", "ある",
        "いる", "する", "なる", "くる", "いく", "みる", "いい", "よい", "いや", "だめ",
        # Short katakana onomatopoeia
        "ニャ", "ワン", "チュ", "ハァ", "アッ", "ンッ", "フッ", "クッ", "エッ", "オッ",
    })
    _AUTO_GLOSSARY_JA_STOP_SUFFIXES = ("委員", "長", "屋", "者", "員", "様", "君", "達", "たち", "師", "士", "官", "婦")
    _AUTO_GLOSSARY_JA_KANJI_RE = re.compile(r'([おご]?)(?<![一-龥])([一-龥]{2,4})(ちゃん|くん|君|さん|様|先生|先輩)')
    _AUTO_GLOSSARY_JA_KATA_RE = re.compile(r'(?<![ァ-ヶー])([ァ-ヶ][ァ-ヶー]{1,7})(ちゃん|くん|君|さん|様|先生|先輩)')
    _AUTO_GLOSSARY_JA_HIRA_RE = re.compile(r'(?<![ぁ-んー])([ぁ-ん][ぁ-んー]{1,3})(ちゃん|くん|君|さん|様|先生|先輩)')
    # Honorific-free recurring katakana character names (must appear >=3x across >=2 pages;
    # bare hiragana without honorifics is excluded to avoid OCR-corrupted/ambiguous guesses)
    _AUTO_GLOSSARY_JA_SELF_KATA_RE = re.compile(
        r'(?:^|[\s、。，．！？!?「」『』（）()…・])([ァ-ヶ][ァ-ヶー]{2,5})(?=の|は|が|を|に|って|以外|だけ|も|と[\s、。！？])'
    )
    _AUTO_GLOSSARY_JA_LOAN_STOP = frozenset({
        "エッチ", "オナニー", "マッサージ", "セックス", "フェラ", "パイズリ", "クリトリス",
        "アナル", "マンコ", "チンポ", "チンコ", "オチンチン", "オマンコ", "オッパイ",
        "パンツ", "ブラ", "スカート", "シャツ", "ベッド", "トイレ", "シャワー", "スマホ",
        "カメラ", "ビデオ", "ゲーム", "アニメ", "マンガ", "テスト", "バイト", "クラス",
        "ホテル", "マンション", "アパート", "レストラン", "カフェ", "コンビニ", "スーパー",
        "メール", "ライン", "ツイッター", "ネット", "テレビ", "ラジオ", "パソコン",
        "オイル", "ローション", "クリーム", "タオル", "シーツ", "クッション", "カーテン",
        "ドスケベ", "スケベ", "エロ", "エロス", "ヤバイ", "マジ", "ガチ", "ダメ", "ムリ",
        "ホント", "チョット", "モット", "ズット", "ヤッパ", "ダッテ", "ミンナ", "アナタ",
        "アンタ", "ワタシ", "アタシ", "ボク", "オレ", "キミ", "センパイ", "センセイ",
        "ママ", "パパ", "サンタ", "メイド", "エルフ", "ゴブリン", "オーク", "スライム",
        "マジック", "スキル", "レベル", "ステータス", "ギルド", "ダンジョン", "パーティー",
        "ハメ撮", "ワンチャン", "スペシャル", "サービス", "ストレス", "スタッフ", "ポイント",
        "テクニック", "リズム", "バランス", "チャンス", "ピンチ", "ショック", "テンション",
        "イメージ", "パターン", "タイプ", "サイズ", "ペース", "コース", "メニュー", "ルーム",
        "キス", "ハグ", "デート", "ラブ", "ハート", "ピンク", "ミルク", "ジュース", "コーヒー",
        "ビール", "ワイン", "ケーキ", "チョコ", "アイス", "フルーツ", "サラダ", "ランチ",
        "ディナー", "モーニング", "ナイト", "タイム", "ライフ", "ワールド", "ストーリー",
        "メンバー", "リーダー", "キャプテン", "マネージャー", "プロデューサー", "アイドル",
        "ヒーロー", "ヒロイン", "ライバル", "パートナー", "フレンド", "ファミリー", "ベビー",
        "ボディ", "スタイル", "ライン", "カーブ", "ヒップ", "バスト", "ウエスト", "ネック",
        "リップ", "キッス", "タッチ", "ソフト", "ハード", "ディープ", "ホット", "ウェット",
        "セクシー", "キューティ", "ビューティ", "ハッピー", "ラッキー", "サプライズ",
        "イッパイ", "オネガイ", "ゴメン", "アリガト", "オハヨウ", "コンバンハ", "サヨナラ",
        "コンナ", "ソンナ", "アンナ", "ドンナ", "ナンカ", "ドウシテ", "ホントウ", "ゼッタイ",
        "イキソウ", "キモチ", "ヤメテ", "マッテ", "ダメッ", "イタイ", "アツイ", "カタイ",
    })

    def _record_recent_history(self, blocks: List[TranslationBlock], max_items: int = 10) -> None:
        """Persists trailing translated dialogue pairs on chapter context for cross-page continuity."""
        pairs = list(getattr(self._chapter_context, "recent_history", None) or [])
        for b in blocks:
            orig = (b.original_text or "").strip()
            tr = (b.translated_text or "").strip()
            if orig and tr and tr != orig and not tr.startswith("[翻译错误"):
                pairs.append((orig, tr))
        if pairs:
            self._chapter_context.recent_history = pairs[-max_items:]

    @staticmethod
    def _build_rolling_summary(base_summary: str, recent_history: List[tuple]) -> str:
        if not recent_history:
            return base_summary
        hist_lines = "\n".join(
            f"- {s} => {d}"
            for s, d in recent_history[-10:]
            if (s or "").strip() and (d or "").strip()
        )
        if not hist_lines:
            return base_summary
        prefix = (base_summary.strip() + "\n") if (base_summary or "").strip() else ""
        return f"{prefix}Recent preceding dialogue (for pronoun/tone continuity only, do NOT re-translate):\n{hist_lines}"

    @classmethod
    def _needs_verbatim_repair(
        cls,
        block: TranslationBlock,
        target_lang: str,
        source_lang: str = "",
        glossary: Optional[Dict[str, str]] = None,
    ) -> bool:
        """
        Detects blocks that were dropped, left verbatim in source script, or contain
        partial untranslated source-language leaks / reasoning tags / circled compat junk.
        """
        orig = (block.original_text or "").strip()
        if not orig:
            return False
        tr = (block.translated_text or "").strip()
        if not tr:
            return True

        # Always repair leaked reasoning tags or circled CJK compatibility hallucinations (U+3200..U+33FF)
        if "<think>" in tr.lower() or "</think>" in tr.lower():
            return True
        if re.search(r'[\u3200-\u33ff]', tr) and not re.search(r'[\u3200-\u33ff]', orig):
            return True

        tgt = (target_lang or "").lower()
        target_is_zh = any(k in tgt for k in ("中", "zh", "ch"))
        if not target_is_zh:
            return False

        has_kana_orig = any('\u3040' <= c <= '\u309f' or '\u30a0' <= c <= '\u30ff' for c in orig)
        has_hangul_orig = any('\uac00' <= c <= '\ud7af' for c in orig)
        latin_words_orig = re.findall(r'[A-Za-z]{2,}', orig)

        # 1. Exact verbatim copy of source script
        if tr == orig:
            return has_kana_orig or has_hangul_orig or len(latin_words_orig) >= 2

        # 2. Mixed-language leak inside Chinese output (strip glossary terms first)
        cleaned_tr = tr
        if glossary:
            for k, v in glossary.items():
                if v:
                    cleaned_tr = cleaned_tr.replace(v, "")
                if k:
                    cleaned_tr = cleaned_tr.replace(k, "")

        has_zh_tr = bool(re.search(r'[\u4e00-\u9fff]', cleaned_tr))

        # 2a. English word leak inside Chinese translation (e.g. '你的 pussy...', '相当 scandalous')
        if has_zh_tr and len(latin_words_orig) >= 2:
            leaked_en = [
                w for w in re.findall(r'[A-Za-z]{4,}', cleaned_tr)
                if w.upper() not in cls._ALLOWED_EN_IN_ZH and not w.isupper()
            ]
            if leaked_en:
                return True

        # 2b. Residual kana leak inside Chinese translation (e.g. '几？ヶ时', 'Ｏ！ションｓ！')
        if has_kana_orig and not ((":" in tr or "：" in tr) and orig in tr):
            kana_in_tr = re.findall(r'[\u3040-\u309f\u30a0-\u30ff]', cleaned_tr)
            if len(kana_in_tr) >= 2:
                return True

        return False

    def _repair_untranslated_blocks(
        self,
        provider: BaseTranslationProvider,
        blocks: List[TranslationBlock],
        source_lang: str,
        target_lang: str,
        context: Optional[TranslationContext],
    ) -> None:
        """Runs a single targeted retry ONLY for blocks omitted, verbatim, or leaking foreign words/kana."""
        if not blocks:
            return
        glossary = context.glossary if context else None
        missed = [
            b for b in blocks
            if self._needs_verbatim_repair(b, target_lang, source_lang=source_lang, glossary=glossary)
        ]
        if not missed:
            return
        # For a 1-block solo call, skip retrying empty/verbatim (already tried solo);
        # only retry solo when a non-empty translation leaked foreign words/kana/tags.
        if len(blocks) == 1:
            tr0 = (blocks[0].translated_text or "").strip()
            orig0 = (blocks[0].original_text or "").strip()
            if not tr0 or tr0 == orig0:
                return
        # If every block in a multi-block batch failed verbatim, avoid doubling full-batch cost
        if len(blocks) > 1 and len(missed) == len(blocks):
            return
        base_summary = context.previous_summary if context else ""
        retry_hint = "IMPORTANT: Translate ALL words completely into pure Simplified Chinese with ZERO untranslated English words or kana."
        repair_ctx = TranslationContext(
            glossary=context.glossary if context else {},
            character_notes=context.character_notes if context else {},
            previous_summary=f"{base_summary}\n{retry_hint}".strip() if base_summary else retry_hint,
            reading_direction=context.reading_direction if context else "rtl",
            page_boundaries=None,
            recent_history=list(context.recent_history) if context else [],
        )
        saved_texts = [b.translated_text for b in missed]
        for b in missed:
            b.translated_text = ""
        try:
            provider.translate_text_blocks(
                missed,
                source_lang=source_lang,
                target_lang=target_lang,
                context=repair_ctx,
                progress_callback=None,
            )
            # Keep previous text if retry returned empty
            for b, prev in zip(missed, saved_texts):
                if not (b.translated_text or "").strip():
                    b.translated_text = prev
        except Exception:
            for b, prev in zip(missed, saved_texts):
                if not b.translated_text:
                    b.translated_text = prev

    def extract_auto_glossary(
        self,
        pages_blocks: List[List[Union[TranslationBlock, Dict[str, Any]]]],
        source_lang: str = "自动识别",
        target_lang: str = "简体中文",
        max_terms: int = 18,
    ) -> Dict[str, str]:
        """
        Scans recurring proper nouns/names across a multi-page manga chapter (honorific stems
        like Xちゃん/Xさん/Xくん/X-san/X-chan) and resolves consistent canonical translations
        in a single lightweight LLM call, merging into chapter glossary without overwriting user terms.
        """
        from collections import Counter, defaultdict
        from app.core.pipeline.utils import clean_translation_syntax

        if not pages_blocks:
            return {}
        provider = self.get_active_provider()
        ep_lower = (getattr(provider.config, "endpoint", "") or "").lower()
        is_local_or_custom = (
            getattr(provider.config, "provider_name", "") in ("custom", "antigravity")
            or "127.0.0.1" in ep_lower
            or "localhost" in ep_lower
        )
        if not provider.config.api_key and not is_local_or_custom:
            return {}

        ja_counts: Counter = Counter()
        ja_self_counts: Counter = Counter()
        ja_self_pages: Dict[str, set] = defaultdict(set)
        en_counts: Counter = Counter()
        from app.core.pipeline.utils import detect_in_scene_prop_block_indices
        for page_idx, blks in enumerate(pages_blocks):
            prop_indices = detect_in_scene_prop_block_indices(blks)
            for b_idx, b in enumerate(blks or []):
                if b_idx in prop_indices:
                    continue
                txt = (b.original_text if isinstance(b, TranslationBlock) else (b.get("original_text") or "")).strip()
                if not txt:
                    continue
                # Japanese honorific stems split by script boundary so preceding particles/verbs
                # (e.g. 'ないとお母さん', '帰るけど赤ちゃん') never bleed into stems, and katakana 'ー' is kept (e.g. 'アーニャ').
                for pfx, stem, hon in self._AUTO_GLOSSARY_JA_KANJI_RE.findall(txt):
                    if (pfx and (pfx + stem) in self._AUTO_GLOSSARY_JA_STOP) or stem in self._AUTO_GLOSSARY_JA_STOP:
                        continue
                    if (stem + hon) in self._AUTO_GLOSSARY_JA_STOP or stem.endswith(self._AUTO_GLOSSARY_JA_STOP_SUFFIXES):
                        continue
                    ja_counts[stem] += 1
                for stem, hon in self._AUTO_GLOSSARY_JA_KATA_RE.findall(txt):
                    if stem[0] in self._AUTO_GLOSSARY_JA_SMALL_START or len(stem.replace("ー", "")) < 2:
                        continue
                    if stem in self._AUTO_GLOSSARY_JA_STOP or stem in self._AUTO_GLOSSARY_JA_LOAN_STOP or (stem + hon) in self._AUTO_GLOSSARY_JA_STOP:
                        continue
                    ja_counts[stem] += 1
                for stem, hon in self._AUTO_GLOSSARY_JA_HIRA_RE.findall(txt):
                    if (
                        stem[0] in self._AUTO_GLOSSARY_JA_SMALL_START
                        or stem.startswith(("お", "ご"))
                        or len(stem.replace("ー", "")) < 2
                    ):
                        continue
                    if stem in self._AUTO_GLOSSARY_JA_STOP or (stem + hon) in self._AUTO_GLOSSARY_JA_STOP:
                        continue
                    ja_counts[stem] += 1
                # Recurring honorific-free katakana character names (e.g. 'ミカサ', 'サヤカ')
                for stem in self._AUTO_GLOSSARY_JA_SELF_KATA_RE.findall(txt):
                    if stem[0] in self._AUTO_GLOSSARY_JA_SMALL_START or stem in self._AUTO_GLOSSARY_JA_STOP or stem in self._AUTO_GLOSSARY_JA_LOAN_STOP:
                        continue
                    ja_self_counts[stem] += 1
                    ja_self_pages[stem].add(page_idx)
                # English honorific stems: e.g. Hisui-san, Ruri-chan, Goda-sensei
                for stem, _hon in re.findall(r'\b([A-Za-z]{3,16})-(san|chan|kun|sensei|sama|senpai)\b', txt, re.I):
                    up = stem.upper()
                    if up not in self._AUTO_GLOSSARY_EN_STOP:
                        en_counts[stem.capitalize()] += 1
                # English Title-Case multi-occurrence proper nouns (not sentence-initial ALL CAPS)
                for m in re.findall(r'(?<=\s)([A-Z][a-z]{3,15})\b', txt):
                    if m.upper() not in self._AUTO_GLOSSARY_EN_STOP:
                        en_counts[m] += 1

        for stem, cnt in ja_self_counts.items():
            if cnt >= 3 and len(ja_self_pages[stem]) >= 2 and stem not in ja_counts:
                ja_counts[stem] = cnt

        existing = self._chapter_context.glossary or {}
        candidates: List[str] = []
        for term, cnt in ja_counts.most_common(max_terms * 2):
            if cnt >= 2 and term not in existing:
                candidates.append(term)
        for term, cnt in en_counts.most_common(max_terms * 2):
            if cnt >= 2 and term not in existing and term.lower() not in {k.lower() for k in existing}:
                candidates.append(term)
        candidates = candidates[:max_terms]
        if not candidates:
            return {}

        probe_blocks = [
            TranslationBlock(id=f"gl_{i}", original_text=term)
            for i, term in enumerate(candidates)
        ]
        probe_ctx = TranslationContext(
            glossary=dict(existing),
            previous_summary=(
                "Each item is a recurring manga character name or proper noun. "
                f"Return ONLY its concise canonical {target_lang} name translation."
            ),
            reading_direction=self._chapter_context.reading_direction,
        )
        try:
            translated = provider.translate_text_blocks(
                probe_blocks,
                source_lang=source_lang,
                target_lang=target_lang,
                context=probe_ctx,
                progress_callback=None,
            )
        except Exception:
            return {}

        learned: Dict[str, str] = {}
        for term, blk in zip(candidates, translated):
            dst = clean_translation_syntax(blk.translated_text or "", term, target_lang=target_lang).strip(" 。，！？!?.,\"'“”「」")
            if (
                not dst
                or dst == term
                or len(dst) > 10
                or "\n" in dst
                or any(p in dst for p in "。！？!?，,")
                or dst.startswith("[翻译错误")
            ):
                continue
            if term not in self._chapter_context.glossary:
                self._chapter_context.glossary[term] = dst
                learned[term] = dst
        return learned

    def translate_pages(
        self,
        pages_blocks: List[List[Union[TranslationBlock, Dict[str, Any]]]],
        source_lang: str = "自动识别",
        target_lang: str = "简体中文",
        onomatopoeia_mode: str = "normal",
        max_blocks_per_batch: int = 20,
        max_pages_per_batch: int = 4,
        max_chars_per_batch: int = 600,
        progress_callback: Optional[Callable[[int, str], None]] = None,
        skip_interjections: bool = False,
        skip_in_scene_props: bool = True,
    ) -> List[List[Any]]:
        """
        Translates multiple consecutive pages while batching adjacent pages into shared LLM
        requests up to (max_pages_per_batch, max_blocks_per_batch, max_chars_per_batch) to reduce
        round-trips and prefill overhead while preserving page boundaries and dialogue continuity.
        """
        if not pages_blocks:
            return []
        if len(pages_blocks) == 1:
            return [
                self.translate(
                    blocks=pages_blocks[0],
                    mode="text",
                    source_lang=source_lang,
                    target_lang=target_lang,
                    progress_callback=progress_callback,
                    onomatopoeia_mode=onomatopoeia_mode,
                    skip_interjections=skip_interjections,
                    skip_in_scene_props=skip_in_scene_props,
                )
            ]

        provider = self.get_active_provider()
        from app.core.pipeline.utils import (
            detect_in_scene_prop_block_indices,
            is_block_ignored_interjection,
            is_block_ignored_onomatopoeia,
        )
        from app.core.translation.prompt_templates import normalize_source_lang

        reading_mode = "manga_rtl"
        if self._chapter_context and self._chapter_context.reading_direction:
            rd = self._chapter_context.reading_direction.lower()
            if rd in ("ltr", "western_ltr"):
                reading_mode = "western_ltr"
            elif rd in ("ttb", "webtoon_ttb", "vertical"):
                reading_mode = "webtoon_ttb"
            elif rd in ("rtl", "manga_rtl"):
                reading_mode = "manga_rtl"
        elif source_lang:
            norm_lang = normalize_source_lang(source_lang)
            if norm_lang == "en":
                reading_mode = "western_ltr"
            elif norm_lang == "ko":
                reading_mode = "webtoon_ttb"

        page_records: List[Dict[str, Any]] = []
        for raw_blocks in pages_blocks:
            is_dict_input = bool(raw_blocks) and isinstance(raw_blocks[0], dict)
            tb_blocks: List[TranslationBlock] = [
                b if isinstance(b, TranslationBlock) else TranslationBlock.from_dict(b)
                for b in (raw_blocks or [])
            ]
            has_reading_order = any(b.reading_order > 0 for b in tb_blocks)
            if has_reading_order:
                x_mult = 1 if reading_mode == "western_ltr" else -1
                tb_blocks.sort(key=lambda b: (b.reading_order if b.reading_order > 0 else 9999, x_mult * b.xmin, b.ymin))
            elif len(tb_blocks) > 1:
                try:
                    from app.core.ocr.reading_order import sort_reading_order
                    tb_blocks = sort_reading_order(tb_blocks, mode=reading_mode)
                except Exception:
                    pass

            prop_indices = detect_in_scene_prop_block_indices(tb_blocks) if skip_in_scene_props else set()
            active_blocks: List[TranslationBlock] = []
            for idx, b in enumerate(tb_blocks):
                if (
                    idx in prop_indices
                    or not (b.original_text and b.original_text.strip())
                    or is_block_ignored_onomatopoeia(b, onomatopoeia_mode)
                    or is_block_ignored_interjection(b, skip_interjections)
                ):
                    b.translated_text = ""
                else:
                    active_blocks.append(b)

            active_chars = sum(len((b.original_text or "").strip()) for b in active_blocks)
            page_records.append({
                "is_dict": is_dict_input,
                "tb_blocks": tb_blocks,
                "active": active_blocks,
                "chars": active_chars,
                "prop_indices": prop_indices,
            })

        # Local demonstration mode when API key is empty on non-local remote providers
        ep_lower = (getattr(provider.config, "endpoint", "") or "").lower()
        is_local_or_custom = (
            getattr(provider.config, "provider_name", "") in ("custom", "antigravity")
            or "127.0.0.1" in ep_lower
            or "localhost" in ep_lower
        )
        if not provider.config.api_key and not is_local_or_custom:
            for rec in page_records:
                for b in rec["active"]:
                    if not b.translated_text:
                        b.translated_text = f"【译】{b.original_text}"
        else:
            # Partition pages into consecutive multi-page groups within block/page/char budget
            groups: List[List[int]] = []
            cur_group: List[int] = []
            cur_blocks = 0
            cur_chars = 0
            for idx, rec in enumerate(page_records):
                n_blk = len(rec["active"])
                if n_blk == 0:
                    continue
                n_chr = rec["chars"]
                if (
                    cur_group
                    and (
                        len(cur_group) >= max_pages_per_batch
                        or cur_blocks + n_blk > max_blocks_per_batch
                        or cur_chars + n_chr > max_chars_per_batch
                    )
                ):
                    groups.append(cur_group)
                    cur_group = []
                    cur_blocks = 0
                    cur_chars = 0
                cur_group.append(idx)
                cur_blocks += n_blk
                cur_chars += n_chr
                if n_blk >= max_blocks_per_batch:
                    groups.append(cur_group)
                    cur_group = []
                    cur_blocks = 0
                    cur_chars = 0
            if cur_group:
                groups.append(cur_group)

            total_groups = max(1, len(groups))
            for g_idx, group in enumerate(groups):
                if len(group) == 1 and len(page_records[group[0]]["active"]) > 25:
                    # Oversized single page: delegate to standard chunking in translate()
                    rec = page_records[group[0]]
                    res = self.translate(
                        blocks=rec["tb_blocks"],
                        mode="text",
                        source_lang=source_lang,
                        target_lang=target_lang,
                        progress_callback=progress_callback,
                        onomatopoeia_mode=onomatopoeia_mode,
                        skip_interjections=skip_interjections,
                    )
                    rec["tb_blocks"] = res
                    continue

                merged_active: List[TranslationBlock] = []
                boundaries: List[int] = []
                for p_idx in group:
                    act = page_records[p_idx]["active"]
                    merged_active.extend(act)
                    boundaries.append(len(act))

                rolling_hist = list(getattr(self._chapter_context, "recent_history", None) or [])
                rolling_summary = self._build_rolling_summary(
                    self._chapter_context.previous_summary, rolling_hist
                )
                batch_ctx = TranslationContext(
                    glossary=self._chapter_context.glossary,
                    character_notes=self._chapter_context.character_notes,
                    previous_summary=rolling_summary,
                    reading_direction=self._chapter_context.reading_direction,
                    page_boundaries=boundaries if len(boundaries) > 1 else None,
                    recent_history=rolling_hist,
                )
                try:
                    provider.translate_text_blocks(
                        merged_active,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        context=batch_ctx,
                        progress_callback=progress_callback if total_groups == 1 else None,
                    )
                    self._repair_untranslated_blocks(
                        provider, merged_active, source_lang, target_lang, batch_ctx
                    )
                except Exception:
                    if len(group) == 1:
                        raise
                    # Safe fallback: isolate per-page if a multi-page request fails
                    for p_idx in group:
                        p_active = page_records[p_idx]["active"]
                        p_hist = list(getattr(self._chapter_context, "recent_history", None) or [])
                        p_ctx = TranslationContext(
                            glossary=self._chapter_context.glossary,
                            character_notes=self._chapter_context.character_notes,
                            previous_summary=self._build_rolling_summary(
                                self._chapter_context.previous_summary, p_hist
                            ),
                            reading_direction=self._chapter_context.reading_direction,
                            page_boundaries=None,
                            recent_history=p_hist,
                        )
                        provider.translate_text_blocks(
                            p_active,
                            source_lang=source_lang,
                            target_lang=target_lang,
                            context=p_ctx,
                            progress_callback=None,
                        )
                        self._repair_untranslated_blocks(
                            provider, p_active, source_lang, target_lang, p_ctx
                        )
                        self._record_recent_history(p_active)

                self._record_recent_history(merged_active)

                if progress_callback and total_groups > 1:
                    pct = int(100 * (g_idx + 1) / total_groups)
                    progress_callback(pct, f"已完成多页批处理翻译 ({g_idx + 1}/{total_groups})")

        from app.core.pipeline.utils import post_process_translated_text
        outputs: List[List[Any]] = []
        for rec in page_records:
            tb_blocks = rec["tb_blocks"]
            prop_indices = rec["prop_indices"]
            for idx, rb in enumerate(tb_blocks):
                if idx in prop_indices or is_block_ignored_onomatopoeia(rb, onomatopoeia_mode) or is_block_ignored_interjection(rb, skip_interjections):
                    rb.translated_text = ""
                elif rb.translated_text:
                    rb.translated_text = post_process_translated_text(
                        rb.translated_text, rb.original_text or "", target_lang=target_lang
                    )
            outputs.append([b.to_dict() for b in tb_blocks] if rec["is_dict"] else tb_blocks)
        return outputs

    # Chapter Glossary & Terminology Continuity
    def set_glossary(self, glossary: Dict[str, str]):
        self._chapter_context.glossary = glossary

    def add_glossary_term(self, term: str, translation: str):
        self._chapter_context.glossary[term] = translation

    def clear_context(self):
        self._chapter_context = TranslationContext()
