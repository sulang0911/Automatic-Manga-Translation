"""
app/core/typography/vertical_layout.py
CJK Vertical Text Rendering with RTL Column Progression, Punctuation Offset,
Kinsoku Shori, Atomic Runs, and Clause/Word-Aware Column Balancing.
"""
from dataclasses import dataclass
from typing import List, Tuple, Dict, Set, Optional
import re

from app.core.typography.line_breaker import (
    GYOTO_KINSOKU,
    GYOMATSU_KINSOKU,
    STRONG_PAUSE_CHARS,
    MEDIUM_PAUSE_CHARS,
    get_cjk_word_break_positions,
)


VERTICAL_GLYPH_MAP: Dict[str, str] = {
    '「': '﹁', '」': '﹂',
    '『': '﹃', '』': '﹄',
    '“': '﹁', '”': '﹂',
    '‘': '﹃', '’': '﹄',
    '（': '︵', '）': '︶',
    '(': '︵', ')': '︶',
    '【': '︻', '】': '︼',
    '[': '︻', ']': '︼',
    '《': '︽', '》': '︾',
    '〔': '︹', '〕': '︺',
    'ー': '丨', '―': '︱', '—': '︱', '─': '︱',
    '…': '︙', '～': '︴', '〜': '︴', '~': '︴',
    '!?': '⁉', '?!': '⁈', '!!': '‼', '??': '⁇'
}

VERT_GYOTO_KINSOKU: Set[str] = GYOTO_KINSOKU | set("﹂﹄︶︼︾︺︙︱︴丨")
VERT_GYOMATSU_KINSOKU: Set[str] = GYOMATSU_KINSOKU | set("﹁﹃︵︻︽︹")
VERT_STRONG_PAUSE: Set[str] = STRONG_PAUSE_CHARS | set("⁉⁈‼⁇")
VERT_MEDIUM_PAUSE: Set[str] = MEDIUM_PAUSE_CHARS | set("﹂﹄︶︼︾︺︙︱︴")

_DOUBLE_PUNCT_PAIRS = [
    ('！？', '⁉'), ('？！', '⁈'), ('！！', '‼'), ('？？', '⁇'),
    ('!?', '⁉'), ('?!', '⁈'), ('!!', '‼'), ('??', '⁇'),
]
_RE_ASCII_ELLIPSIS = re.compile(r'\.{3,}')
_RE_VERT_UNIT = re.compile(
    r'︙{2,}'          # Keep vertical ellipsis pair together (……)
    r'|︱{2,}'         # Keep vertical em-dash pair together (——)
    r'|[A-Za-z0-9]+'   # Keep short ASCII words & multi-digit numbers together
    r'|.'              # Single character
)

CORNER_PUNCTUATION = set("。、，．")


@dataclass(frozen=True)
class VerticalGlyph:
    char: str
    x: float
    y: float
    offset_x: float
    offset_y: float


@dataclass(frozen=True)
class VerticalColumn:
    col_index: int
    x_center: float
    glyphs: List[VerticalGlyph]
    height: float


class VerticalLayoutEngine:
    """
    RTL column progression, top-to-bottom character stack,
    with glyph rotation, punctuation corner shifts, Kinsoku Shori,
    and clause/word-aware balanced vertical column wrapping.
    """
    def __init__(
        self,
        column_spacing_ratio: float = 1.25,
        char_spacing_ratio: float = 1.10
    ):
        self.column_spacing_ratio = column_spacing_ratio
        self.char_spacing_ratio = char_spacing_ratio

    @staticmethod
    def _preprocess_vertical_text(text: str) -> str:
        # Strip variation selectors so emoji like ❤️ stay a single glyph cell
        processed = text.replace("\ufe0f", "").replace("\ufe0e", "")
        processed = _RE_ASCII_ELLIPSIS.sub("……", processed)
        for pair, repl in _DOUBLE_PUNCT_PAIRS:
            processed = processed.replace(pair, repl)
        return processed

    @staticmethod
    def _tokenize_vertical_units(
        mapped_text: str,
        raw_text: str,
        max_chars_per_col: int,
    ) -> Tuple[List[List[str]], List[int]]:
        """
        Groups inseparable vertical units (`︙︙`, `︱︱`, short ASCII words/numbers)
        and tracks each unit's end character index in `raw_text` for word-boundary checks.
        """
        units: List[List[str]] = []
        unit_char_ends: List[int] = []
        for m in _RE_VERT_UNIT.finditer(mapped_text):
            seg = m.group(0)
            start, end = m.start(), m.end()
            # Only keep multi-char unit atomic if it fits inside a single column;
            # otherwise break into individual chars so it never overflows vertically.
            if len(seg) > 1 and len(seg) <= max_chars_per_col:
                units.append(list(seg))
                unit_char_ends.append(end)
            else:
                for offset, ch in enumerate(seg):
                    units.append([ch])
                    unit_char_ends.append(start + offset + 1)
        return units, unit_char_ends

    @staticmethod
    def _greedy_wrap_units(
        units: List[List[str]],
        max_chars_per_col: int,
    ) -> List[List[str]]:
        columns: List[List[str]] = []
        current_col: List[str] = []

        for unit in units:
            first_ch = unit[0]
            if len(current_col) + len(unit) > max_chars_per_col and current_col:
                # Kinsoku Shori: prevent forbidden chars at column top or opening brackets at column bottom
                if first_ch in VERT_GYOTO_KINSOKU and len(current_col) >= 2:
                    split_at = len(current_col) - 1
                    while split_at > 1 and (
                        current_col[split_at] in VERT_GYOTO_KINSOKU
                        or current_col[split_at - 1] in VERT_GYOMATSU_KINSOKU
                    ):
                        split_at -= 1
                    if split_at >= 1 and current_col[split_at] not in VERT_GYOTO_KINSOKU:
                        carry = current_col[split_at:]
                        if len(carry) + len(unit) <= max_chars_per_col:
                            columns.append(current_col[:split_at])
                            current_col = carry + list(unit)
                            continue
                    # Oikomi fallback if carry wouldn't fit cleanly
                    current_col.extend(unit)
                    columns.append(current_col)
                    current_col = []
                elif current_col[-1] in VERT_GYOMATSU_KINSOKU and len(current_col) >= 2:
                    split_at = len(current_col) - 1
                    while split_at > 0 and current_col[split_at - 1] in VERT_GYOMATSU_KINSOKU:
                        split_at -= 1
                    if split_at >= 1:
                        carry = current_col[split_at:]
                        columns.append(current_col[:split_at])
                        current_col = carry + list(unit)
                    else:
                        columns.append(current_col)
                        current_col = list(unit)
                else:
                    columns.append(current_col)
                    current_col = list(unit)
            else:
                current_col.extend(unit)

        if current_col:
            columns.append(current_col)
        return columns

    @staticmethod
    def _balanced_wrap_units(
        units: List[List[str]],
        unit_char_ends: List[int],
        target_cols: int,
        max_chars_per_col: int,
        raw_paragraph: str,
    ) -> Optional[List[List[str]]]:
        """
        Constrained DP balanced vertical wrapping producing <= target_cols columns where
        every column fits within max_chars_per_col and obeys strict Kinsoku rules,
        preferring clause breaks, preserving Chinese words, and avoiding 1-2 char orphan tails.
        """
        n = len(units)
        if n < 2 or target_cols < 2 or n > 140:
            return None

        word_ends = get_cjk_word_break_positions(raw_paragraph)
        prefix_len = [0] * (n + 1)
        for idx, u in enumerate(units):
            prefix_len[idx + 1] = prefix_len[idx] + len(u)

        total_chars = prefix_len[n]
        avg_len = min(float(max_chars_per_col), float(total_chars) / float(target_cols))
        inf = float("inf")
        dp: List[List[float]] = [[inf] * (n + 1) for _ in range(target_cols + 1)]
        parent: List[List[int]] = [[-1] * (n + 1) for _ in range(target_cols + 1)]
        dp[0][0] = 0.0

        for k in range(1, target_cols + 1):
            for i in range(0, n):
                base_cost = dp[k - 1][i]
                if base_cost == inf:
                    continue
                if k > 1 and units[i][0] in VERT_GYOTO_KINSOKU:
                    continue

                for j in range(i + 1, n + 1):
                    col_len = prefix_len[j] - prefix_len[i]
                    if col_len > max_chars_per_col:
                        break
                    last_ch = units[j - 1][-1]
                    if j < n and last_ch in VERT_GYOMATSU_KINSOKU:
                        continue
                    if j < n and units[j][0] in VERT_GYOTO_KINSOKU:
                        continue

                    diff = (col_len - avg_len) / max(1.0, float(max_chars_per_col))
                    cost = (diff * diff) * 14.0

                    if j == n:
                        # Strongly penalize 1-2 char orphan tail columns when multi-column
                        if col_len <= 2 and avg_len >= 3.0:
                            cost += 8.0 + (3 - col_len) * 3.0
                        elif col_len < avg_len * 0.45:
                            cost += 6.0 * ((avg_len * 0.45 - col_len) / max(1.0, avg_len))
                    else:
                        if last_ch in VERT_STRONG_PAUSE:
                            cost -= 3.8
                        elif last_ch in VERT_MEDIUM_PAUSE:
                            cost -= 2.4
                        if word_ends is not None:
                            if unit_char_ends[j - 1] not in word_ends:
                                cost += 4.5

                    cand = base_cost + cost
                    if cand < dp[k][j]:
                        dp[k][j] = cand
                        parent[k][j] = i

        best_k = min(range(1, target_cols + 1), key=lambda k: dp[k][n])
        if dp[best_k][n] == inf:
            return None

        cols: List[List[str]] = []
        cur_j = n
        cur_k = best_k
        while cur_k > 0 and cur_j > 0:
            prev_i = parent[cur_k][cur_j]
            if prev_i < 0:
                return None
            col_chars: List[str] = []
            for u in units[prev_i:cur_j]:
                col_chars.extend(u)
            cols.append(col_chars)
            cur_j = prev_i
            cur_k -= 1
        cols.reverse()
        return cols if cols else None

    def wrap_vertical_columns(
        self,
        text: str,
        max_height: float,
        font_size: float,
        balance: bool = True,
    ) -> List[List[str]]:
        """
        Split text into vertical columns that fit within max_height,
        applying vertical punctuation replacements, Kinsoku Shori rules,
        and clause/word-aware column balancing.
        """
        processed = self._preprocess_vertical_text(text)

        char_step = font_size * self.char_spacing_ratio
        if max_height >= font_size and char_step > 1e-6:
            max_chars_per_col = max(1, 1 + int((max_height - font_size) / char_step))
        else:
            max_chars_per_col = 1

        columns: List[List[str]] = []
        paragraphs = processed.split("\n")
        for p in paragraphs:
            trimmed = p.strip()
            if not trimmed:
                continue
            mapped = "".join(VERTICAL_GLYPH_MAP.get(ch, ch) for ch in trimmed)
            units, unit_ends = self._tokenize_vertical_units(mapped, trimmed, max_chars_per_col)
            greedy_cols = self._greedy_wrap_units(units, max_chars_per_col)
            if balance and len(greedy_cols) >= 2:
                bal = self._balanced_wrap_units(
                    units, unit_ends, len(greedy_cols), max_chars_per_col, trimmed
                )
                columns.extend(bal if bal is not None else greedy_cols)
            else:
                columns.extend(greedy_cols)

        return columns if columns else [[VERTICAL_GLYPH_MAP.get(c, c) for c in processed]]

    def compute_layout(
        self,
        text: str,
        font_size: float,
        box_x: float,
        box_y: float,
        box_w: float,
        box_h: float,
        balance: bool = True,
    ) -> Tuple[List[VerticalColumn], float, float]:
        """
        Compute exact 2D coordinates for vertical RTL columns and stacked glyphs.
        Returns (columns, total_width, total_height).
        """
        col_width = font_size * self.column_spacing_ratio
        char_height = font_size * self.char_spacing_ratio

        raw_cols = self.wrap_vertical_columns(text, box_h, font_size, balance=balance)
        num_cols = len(raw_cols)
        total_width = num_cols * col_width

        # Right-to-Left (RTL) progression:
        # Col 0 sits at the far right of the centered text block
        center_x = box_x + box_w / 2.0
        start_x = center_x + (total_width / 2.0) - (col_width / 2.0)

        columns: List[VerticalColumn] = []
        max_col_h = 0.0

        for col_idx, col_chars in enumerate(raw_cols):
            # RTL X position: subtract column offset
            col_x = start_x - col_idx * col_width
            col_h = len(col_chars) * char_height
            max_col_h = max(max_col_h, col_h)

            # Center column vertically within box_h
            start_y = box_y + (box_h - col_h) / 2.0 + (char_height / 2.0)

            glyphs: List[VerticalGlyph] = []
            for j, ch in enumerate(col_chars):
                glyph_y = start_y + j * char_height
                # Punctuation shift: shift periods/commas to upper-right quadrant
                ox, oy = (0.0, 0.0)
                if ch in CORNER_PUNCTUATION:
                    ox = font_size * 0.28
                    oy = -font_size * 0.28

                glyphs.append(VerticalGlyph(char=ch, x=col_x, y=glyph_y, offset_x=ox, offset_y=oy))

            columns.append(VerticalColumn(
                col_index=col_idx,
                x_center=col_x,
                glyphs=glyphs,
                height=col_h
            ))

        return columns, total_width, max_col_h
