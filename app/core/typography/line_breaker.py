"""
app/core/typography/line_breaker.py
CJK Kinsoku Shori (JIS X 4051) Line-Breaking Rules, Clause/Word-Aware Balanced Wrapping,
and Western Word-Wrapping.
"""
import logging
import re
import warnings
from typing import List, Optional, Protocol, Set


# JIS X 4051 Characters forbidden from beginning a line (Gyōtō Kinsoku / 行頭禁则)
GYOTO_KINSOKU: Set[str] = set(
    ")]}⟩》」』】〕’”\"'>）］｝〉》」』】〕’”）｠"
    "、。，．・：；？！‼⁇⁈⁉"
    "ー〜～~—―─…‥ヽヾゝゞ々〻"
    "ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ"
    "°′″℃％‰¢"
    "♡♥❤♪♫♬☆★▽▼"
)

# JIS X 4051 Characters forbidden from ending a line (Gyōmatsu Kinsoku / 行末禁则)
GYOMATSU_KINSOKU: Set[str] = set(
    "([{⟨《「『【〔‘“\"'<（［｛〈《「『【〔‘“（｟"
    "￥＄￡€№§©®"
)

# Natural clause boundaries for balanced manga dialogue line/column breaks
STRONG_PAUSE_CHARS: Set[str] = set("。！？!?‼⁈⁉")
MEDIUM_PAUSE_CHARS: Set[str] = set("，、；：,;:…—―─」』”’）)】》〕")

_JIEBA_INIT_STATE = 0  # 0=uninitialized, 1=available, -1=unavailable
_JIEBA_MOD = None


def get_cjk_word_break_positions(text: str) -> Optional[Set[int]]:
    """
    Returns valid word-end character offsets in `text` via lazy-loaded jieba segmentation,
    so balanced line/column breaking avoids splitting 2-4 char Chinese words/names in half.
    Returns None gracefully if jieba is not installed.
    """
    global _JIEBA_INIT_STATE, _JIEBA_MOD
    if not text or not re.search(r'[\u4e00-\u9fff]', text):
        return None
    if _JIEBA_INIT_STATE == 0:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import jieba  # type: ignore
                jieba.setLogLevel(logging.WARNING)
            _JIEBA_MOD = jieba
            _JIEBA_INIT_STATE = 1
        except Exception:
            _JIEBA_INIT_STATE = -1
    if _JIEBA_INIT_STATE != 1 or _JIEBA_MOD is None:
        return None
    try:
        ends: Set[int] = set()
        pos = 0
        for word in _JIEBA_MOD.cut(text, cut_all=False):
            pos += len(word)
            ends.add(pos)
        return ends
    except Exception:
        return None


class TextWidthMeasurer(Protocol):
    """Protocol for querying text advance width in pixels."""
    def measure_width(self, text: str, font_size: float) -> float:
        ...


class DefaultCharWidthMeasurer:
    """Fallback proportional width measurer when font rendering context is not initialized."""
    def measure_width(self, text: str, font_size: float) -> float:
        width = 0.0
        for ch in text:
            if re.search(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', ch):
                width += font_size * 1.0
            elif ch in ".,'!;: ":
                width += font_size * 0.3
            elif ch in "mwMW":
                width += font_size * 0.85
            else:
                width += font_size * 0.55
        return width


class LineBreaker:
    """
    Manga dialogue line breaker supporting CJK Kinsoku Shori (including consecutive
    prohibited punctuation & atomic ellipsis/dash runs), semantic/balanced DP line
    breaking to avoid orphan tails and split words, and Western word-wrapping.
    """

    TOKEN_PATTERN = re.compile(
        r'[a-zA-Z0-9_\-]+(?:\'[a-zA-Z0-9_\-]+)*'    # Latin words & numbers
        r'|\s+'                                     # Whitespace
        r'|…{2,}|\.{3,}'                            # Inseparable ellipsis runs (…… / ...)
        r'|[—―─]{2,}'                               # Inseparable em-dash runs (——)
        r'|[！？!?]{2,}'                            # Inseparable double/multi punct (！？ / ！！)
        r'|[\U00010000-\U0010ffff][\ufe0e\ufe0f]?'  # Emoji + optional variation selector
        r'|[\u2600-\u27bf][\ufe0e\ufe0f]?'          # Symbols/dingbats + optional VS (♡♥❤♪✨)
        r'|[\u4e00-\u9fff]'                         # CJK Unified Ideographs
        r'|[\u3040-\u309f]'                         # Hiragana
        r'|[\u30a0-\u30ff]'                         # Katakana
        r'|[\uac00-\ud7af]'                         # Hangul
        r'|[^\w\s]'                                 # Single punctuation & symbols
    )

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        tokens: List[str] = []
        pos = 0
        for match in cls.TOKEN_PATTERN.finditer(text):
            if match.start() > pos:
                tokens.extend(list(text[pos:match.start()]))
            tokens.append(match.group(0))
            pos = match.end()
        if pos < len(text):
            tokens.extend(list(text[pos:]))
        return [t for t in tokens if t]

    @classmethod
    def is_cjk(cls, text: str) -> bool:
        return bool(re.search(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', text))

    def wrap_text(
        self,
        text: str,
        max_width: float,
        font_size: float,
        measurer: TextWidthMeasurer,
        balance: bool = True,
    ) -> List[str]:
        paragraphs = text.split("\n")
        all_lines: List[str] = []

        for p in paragraphs:
            trimmed = p.strip()
            if not trimmed:
                continue
            tokens = self.tokenize(trimmed)
            p_lines = self._wrap_paragraph_tokens(
                tokens, max_width, font_size, measurer, balance=balance, raw_paragraph=trimmed
            )
            all_lines.extend(p_lines)

        return all_lines if all_lines else [text]

    def _greedy_wrap_tokens(
        self,
        tokens: List[str],
        max_width: float,
        font_size: float,
        measurer: TextWidthMeasurer,
    ) -> List[str]:
        lines: List[str] = []
        current_tokens: List[str] = []

        for token in tokens:
            test_tokens = current_tokens + [token]
            test_str = "".join(test_tokens).strip()
            test_w = measurer.measure_width(test_str, font_size)

            if test_w <= max_width or not current_tokens:
                current_tokens.append(token)
            else:
                # 1. Gyōtō Kinsoku: walk backwards across consecutive prohibited tokens
                #    so pairs like `），` or `”！` never leave a closing bracket at line start.
                if token and token[0] in GYOTO_KINSOKU:
                    split_at = len(current_tokens) - 1
                    while split_at > 1 and (
                        not current_tokens[split_at].strip()
                        or current_tokens[split_at][0] in GYOTO_KINSOKU
                        or (current_tokens[split_at - 1].strip() and current_tokens[split_at - 1][-1] in GYOMATSU_KINSOKU)
                    ):
                        split_at -= 1
                    if (
                        split_at >= 1
                        and current_tokens[split_at].strip()
                        and current_tokens[split_at][0] not in GYOTO_KINSOKU
                    ):
                        carry = current_tokens[split_at:]
                        prefix = "".join(current_tokens[:split_at]).strip()
                        if prefix:
                            lines.append(prefix)
                        current_tokens = carry + [token]
                        continue
                    # Oikomi fallback when the whole line cannot yield a legal start
                    current_tokens.append(token)
                    lines.append("".join(current_tokens).strip())
                    current_tokens = []
                    continue

                # 2. Gyōmatsu Kinsoku: walk backwards across consecutive opening brackets
                if current_tokens and current_tokens[-1].strip() and current_tokens[-1][-1] in GYOMATSU_KINSOKU:
                    split_at = len(current_tokens) - 1
                    while split_at > 0 and current_tokens[split_at - 1].strip() and current_tokens[split_at - 1][-1] in GYOMATSU_KINSOKU:
                        split_at -= 1
                    if split_at >= 1:
                        carry = current_tokens[split_at:]
                        prefix = "".join(current_tokens[:split_at]).strip()
                        if prefix:
                            lines.append(prefix)
                        current_tokens = carry + ([token] if token.strip() else [])
                        continue

                # Standard break
                lines.append("".join(current_tokens).strip())
                current_tokens = [token] if token.strip() else []

        if current_tokens:
            final_str = "".join(current_tokens).strip()
            if final_str:
                lines.append(final_str)

        return lines

    def _balanced_wrap_tokens(
        self,
        tokens: List[str],
        target_lines: int,
        max_width: float,
        font_size: float,
        measurer: TextWidthMeasurer,
        raw_paragraph: str,
    ) -> Optional[List[str]]:
        """
        Constrained DP balanced wrapping producing <= target_lines lines where every line
        fits within max_width and obeys strict Kinsoku rules, while preferring clause
        boundaries, avoiding mid-word CJK splits, and eliminating short orphan tail lines.
        """
        n = len(tokens)
        if n < 2 or target_lines < 2 or n > 160:
            return None

        # Precompute token character offsets for CJK word-boundary checks
        word_ends = get_cjk_word_break_positions(raw_paragraph)
        tok_char_ends: List[int] = []
        pos = 0
        for tok in tokens:
            pos += len(tok)
            tok_char_ends.append(pos)

        # Prefix single-token width estimate for fast pruning
        tok_ws = [measurer.measure_width(t, font_size) for t in tokens]
        prefix_w = [0.0] * (n + 1)
        for idx, tw in enumerate(tok_ws):
            prefix_w[idx + 1] = prefix_w[idx] + tw

        total_w = max(1.0, prefix_w[n])
        avg_w = min(max_width, total_w / float(target_lines))
        width_cache: dict[tuple[int, int], float] = {}

        def _span_str(i: int, j: int) -> str:
            return "".join(tokens[i:j]).strip()

        def _span_width(i: int, j: int) -> float:
            key = (i, j)
            if key not in width_cache:
                width_cache[key] = measurer.measure_width(_span_str(i, j), font_size)
            return width_cache[key]

        # dp[k][j] = (min_cost, prev_i) for splitting tokens[:j] into exactly k lines
        inf = float("inf")
        dp: List[List[float]] = [[inf] * (n + 1) for _ in range(target_lines + 1)]
        parent: List[List[int]] = [[-1] * (n + 1) for _ in range(target_lines + 1)]
        dp[0][0] = 0.0

        for k in range(1, target_lines + 1):
            for i in range(0, n):
                base_cost = dp[k - 1][i]
                if base_cost == inf:
                    continue
                # Skip leading whitespace token at line start
                eff_i = i
                while eff_i < n and not tokens[eff_i].strip():
                    eff_i += 1
                if eff_i >= n:
                    continue
                first_tok = tokens[eff_i]
                if k > 1 and first_tok[0] in GYOTO_KINSOKU:
                    continue

                for j in range(eff_i + 1, n + 1):
                    if k < target_lines and j == n:
                        # Allow finishing earlier than target_lines only if remaining lines unused
                        pass
                    # Fast upper-bound prune before exact PIL measurement
                    if j > eff_i + 1 and (prefix_w[j] - prefix_w[eff_i]) > max_width * 1.25:
                        break
                    line_txt = _span_str(eff_i, j)
                    if not line_txt:
                        continue
                    w = _span_width(eff_i, j)
                    if w > max_width and j > eff_i + 1:
                        break

                    # Trailing whitespace check: evaluate last non-space token
                    last_idx = j - 1
                    while last_idx > eff_i and not tokens[last_idx].strip():
                        last_idx -= 1
                    last_tok = tokens[last_idx]

                    # Enforce Gyōmatsu Kinsoku on non-final lines
                    if j < n and last_tok[-1] in GYOMATSU_KINSOKU:
                        continue
                    # Lookahead: next non-space token cannot violate Gyōtō Kinsoku
                    if j < n:
                        nxt = j
                        while nxt < n and not tokens[nxt].strip():
                            nxt += 1
                        if nxt < n and tokens[nxt][0] in GYOTO_KINSOKU:
                            continue

                    # Compute aesthetic penalty
                    diff = (w - avg_w) / max(1.0, max_width)
                    cost = (diff * diff) * 12.0

                    if j == n:
                        # Strongly penalize short orphan tail lines (1-2 chars / <45% of average width)
                        if w < avg_w * 0.45:
                            shortfall = (avg_w * 0.45 - w) / max(1.0, avg_w)
                            cost += 9.0 * shortfall + 2.5
                    else:
                        end_ch = last_tok[-1]
                        if end_ch in STRONG_PAUSE_CHARS:
                            cost -= 3.5
                        elif end_ch in MEDIUM_PAUSE_CHARS:
                            cost -= 2.2
                        if word_ends is not None:
                            char_boundary = tok_char_ends[last_idx]
                            if char_boundary not in word_ends:
                                cost += 4.5

                    cand = base_cost + cost
                    if cand < dp[k][j]:
                        dp[k][j] = cand
                        parent[k][j] = i

        best_k = min(range(1, target_lines + 1), key=lambda k: dp[k][n])
        if dp[best_k][n] == inf:
            return None

        result: List[str] = []
        cur_j = n
        cur_k = best_k
        while cur_k > 0 and cur_j > 0:
            prev_i = parent[cur_k][cur_j]
            if prev_i < 0:
                return None
            seg = _span_str(prev_i, cur_j)
            if seg:
                result.append(seg)
            cur_j = prev_i
            cur_k -= 1
        result.reverse()
        return result if result else None

    def _wrap_paragraph_tokens(
        self,
        tokens: List[str],
        max_width: float,
        font_size: float,
        measurer: TextWidthMeasurer,
        balance: bool = True,
        raw_paragraph: str = "",
    ) -> List[str]:
        greedy = self._greedy_wrap_tokens(tokens, max_width, font_size, measurer)
        if not balance or len(greedy) < 2:
            return greedy

        balanced = self._balanced_wrap_tokens(
            tokens=tokens,
            target_lines=len(greedy),
            max_width=max_width,
            font_size=font_size,
            measurer=measurer,
            raw_paragraph=raw_paragraph or "".join(tokens),
        )
        return balanced if balanced is not None else greedy
