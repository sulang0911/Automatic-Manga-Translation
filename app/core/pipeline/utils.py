"""
app/core/pipeline.py
Core pipeline execution utilities, language routing, domain slang mapping, and translation post-processing.
Provides unified English language prioritization, syntax artifact cleanup, and comic slang disambiguation.
"""
import math
import re
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)

# Matches a speaker prefix at the start of a line or mid-line after sentence/quote punctuation:
# e.g. (Suk), (Jun), [Yuna], (锡), （锡）, (俊), （俊）, [由奈], 【由奈】
SPEAKER_LINE_RE = re.compile(
    r'^\s*[\(\[\{（【〔][A-Za-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af_.\- ]{1,14}[\)\]\}）】〕]'
)
SPEAKER_SPLIT_RE = re.compile(
    r'(?:^|(?<=[。！？!?.”"」』）】〕\s]))[ \t]*(?=[\(\[\{（【〔][^)\]\}）】〕\n]{1,14}[\)\]\}）】〕]\s*[“"「『（\(]?)'
)


def format_speaker_dialogue(text: str, original_text: str = "") -> Tuple[str, int]:
    """
    Ensures multi-speaker dialogue lines (e.g. '(Suk) "..." (Jun) "..."' or '(锡)「...」(俊)「...」')
    are cleanly separated onto individual lines with '\\n' rather than merged into one paragraph.
    Returns (formatted_text, speaker_turn_count).
    """
    if not text:
        return text, 0

    norm = SPEAKER_SPLIT_RE.sub("\n", text.strip())
    lines = [ln.strip() for ln in norm.split("\n") if ln.strip()]
    speaker_cnt = sum(1 for ln in lines if SPEAKER_LINE_RE.match(ln))
    if speaker_cnt >= 2:
        return "\n".join(lines), speaker_cnt

    if original_text:
        orig_norm = SPEAKER_SPLIT_RE.sub("\n", original_text.strip())
        orig_lines = [ln.strip() for ln in orig_norm.split("\n") if ln.strip()]
        orig_spk = sum(1 for ln in orig_lines if SPEAKER_LINE_RE.match(ln))
        t_lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if orig_spk >= 2 and len(t_lines) >= 2:
            return "\n".join(t_lines), len(t_lines)

    return text, speaker_cnt


# Domain slang and abbreviations dictionary for manga / comic translation
DOMAIN_SLANG_MAP: Dict[str, str] = {
    "GF": "girlfriend",
    "gf": "girlfriend",
    "BF": "boyfriend",
    "bf": "boyfriend",
    "BF's": "boyfriend's",
    "bf's": "boyfriend's",
    "BFs": "boyfriends",
    "bfs": "boyfriends",
    "no-fap": "no-fap",
    "nofap": "no-fap",
    "No-fap": "no-fap",
    "No-Fap": "no-fap",
}

DOMAIN_SLANG_TRANSLATIONS: Dict[str, str] = {
    "gf": "女朋友",
    "girlfriend": "女朋友",
    "bf": "男朋友",
    "boyfriend": "男朋友",
    "bf's": "男朋友的",
    "no-fap": "禁欲",
    "nofap": "禁欲",
}


def normalize_domain_slang(text: str) -> str:
    """
    Normalizes domain slang and common manga abbreviations (GF, BF, no-fap)
    so downstream translation engines can process them with maximum semantic fidelity.
    """
    if not text:
        return ""
    
    normalized = re.sub(r'\bGF\b', 'girlfriend', text)
    normalized = re.sub(r"\bBF['’]s\b", "boyfriend's", normalized)
    normalized = re.sub(r'\bBF\b', 'boyfriend', normalized)
    normalized = re.sub(r'\b(no[-_ ]?fap)\b', 'no-fap', normalized, flags=re.IGNORECASE)
    
    return normalized


def clean_ocr_syntax(text: str) -> str:
    """
    Sanitizes OCR-detected English text while preserving speaker-turn line breaks ('\\n').
    """
    if not text:
        return ""
    
    t = text.strip()
    t = re.sub(r'(\b\w+)\s*[:;]\s*([a-zA-Z]+)\b', r'\1 \2', t)
    t = re.sub(r'[:;]\s*$', '', t)
    t = t.replace('》', '!').replace('《', '').replace('「', '"').replace('」', '"')
    
    # Normalize horizontal double spaces while preserving '\n' line breaks
    raw_lines = [re.sub(r'[ \t]{2,}', ' ', ln).strip() for ln in t.splitlines() if ln.strip()]
    t = "\n".join(raw_lines)
    t, _ = format_speaker_dialogue(t)
    return t


_TRAD_TO_SIMP_TABLE = str.maketrans(
    "團戲時樂機殺為獎獲聲莊設請謎這進遊運開間隨題麼體讓說們氣變樣對還點過給裡個嗎會學長輩實戰場隊員愛麗寫動務勝勢區參雙發問喜單圍國圓壞壓報夢奪奮導將專尊層屬歲島師帶幫廣廠應張強彈歸當錄從復微德慘態戶執揚換損據操擔擊敵數整斷無書東條來極業構標權歡步歷殘決沒洩淺淨溫測準滿演漢漫潔潛潤濁激濕濟煩熱燈燒營爛爭牆獨獄獸現產電畫異盡監盤眾睜督確礎禮視禍種稱積穩窮竟筆策簡算管節範築紅納純紙級細終組結絕統絲經綠維網緊線練編緣縫縮縱總繁織續罰罵罷羅義習翻考聽職聯脅脫腦腳腸膠膩臉膿興舉舊艦藝萊蓮獲菜華葉葛葡董葬蔥葵蒙蒜蒼蓋蔬蕩蕭薩藏藥藤蘇蘋處虛號虧蟲蝕螢蟬蟹蟻術街衛衝襲裝補製複褲襪見規覺覽觀觸計訊討訓託記訛訝訟訣訪許訴診註證評詛詞詢試詩話該詳誇認誕誘語誠誤誰課調談諒論諦諧諫謀諸諾謁謂謄謊謎謗謙講謝謠謹識譜警譯議護譽讀讚豐豬貓貝貞負財貢貧貨販貪貫責貯貴貶買貸費貼貿賀資賈賊賑賓賜賞賠賢賣賤賦質賬賭賴賺賽贈贊贏趙趕趁越趨跡踐車軌軍軒軟較載輔輕輛輝輩輪輯輸轉轍轟辭辦辨辯農迅迎返違連遲達遙遜遞適遭遮遷選遺避邀邁邊邏郵鄰鄭鄉酷酸醉醜醫醬釀釋針釣鈴鐵銀銅銘銷鋪鋁錄錢錦錫錯鍋鍵鍾鎖鎮鏡鐘鑑鑄鑒長門閉閑悶閘鬧聞閥閣閱閹閻闡闊關陰陳陸陽隆隊階際障隱險隻雄雜雞離難雲電霧頭頁頂頃項順須頑顧頓頒頌預領頗頸頻顆題額顏願顛類顯風飄飛飢飯飲飽飾餅養餐餘館馬馳驅駁駐駕駛駝罵驕驗驚髮鬆鬍鬥鬱魅魚魯鮮鯨鳥鳴鴉鴨鴻鵝鶴鷹鹽麥麵點黨鼠齊齒齡龍龜宮篠筿",
    "团戏时乐机杀为奖获声庄设请谜这进游运开间随题么体让说们气变样对还点过给里个吗会学长辈实战场队员爱丽写动务胜势区参双发问喜单围国圆坏压报梦夺奋导将专尊层属岁岛师带帮广厂应张强弹归当录从复微德惨态户执扬换损据操担击敌数整断无书东条来极业构标权欢步历残决没泄浅净温测准满演汉漫洁潜润浊激湿济烦热灯烧营烂争墙独狱兽现产电画异尽监盘众睁督确础礼视祸种称积稳穷竟笔策简算管节范筑红纳纯纸级细终组结绝统丝经绿维网紧线练编缘缝缩纵总繁织续罚骂罢罗义习翻考听职联胁脱脑脚肠胶腻脸脓兴举旧舰艺莱莲获菜华叶葛葡董葬葱葵蒙蒜苍盖蔬荡萧萨藏药藤苏苹处虚号亏虫蚀萤蝉蟹蚁术街卫冲袭装补制复裤袜见规觉览观触计讯讨训托记讹讶讼诀访许诉诊注证评诅词询试诗话该详夸认诞诱语诚误谁课调谈谅论谛谐谏谋诸诺谒谓誊谎谜谤谦讲谢谣谨识谱警译议护誉读赞丰猪猫贝贞负财贡贫货贩贪贯责贮贵贬买贷费贴贸贺资贾贼赈宾赐赏赔贤卖贱赋质账赌赖赚赛赠赞赢赵赶趁越趋迹践车轨军轩软较载辅轻辆辉辈轮辑输转辙轰辞办辨辩农迅迎返违连迟达遥逊递适遭遮迁选遗避邀迈边逻邮邻郑乡酷酸醉丑医酱酿释针钓铃铁银铜铭销铺铝录钱锦锡错锅键钟锁镇镜钟鉴铸鉴长门闭闲闷闸闹闻阀阁阅阉阎阐阔关阴陈陆阳隆队阶际障隐险只雄杂鸡离难云电雾头页顶顷项顺须顽顾顿颁颂预领颇颈频颗题额颜愿颠类显风飘飞饥饭饮饱饰饼养餐余馆马驰驱驳驻驾驶驼骂骄验惊发松胡斗郁魅鱼鲁鲜鲸鸟鸣鸦鸭鸿鹅鹤鹰盐麦面点党鼠齐齿龄龙龟宫筱筱",
)
_RE_THINK_BLOCK = re.compile(r'<(?:think|thought|reasoning)>[\s\S]*?</(?:think|thought|reasoning)>', re.IGNORECASE)
_RE_CHAT_TOKENS = re.compile(r'<\|im_end\|>|<\|im_start\|>|</s>|<\|endoftext\|>', re.IGNORECASE)
_RE_CIRCLED_COMPAT = re.compile(r'[\u3200-\u33ff]+')
_RE_TRAD_ZHU_ASPECT = re.compile(
    r'(?<=[看等笑说站坐拿抱睡走活对向沿顺随为用想望穿戴指挨听说写读讲做打吃喝哭摸踩抓拉推躺跪趴蹲躲藏追跑飞跳唱])著|著(?=[急了着这那])'
)
_RE_CJK_ASCII_COMMA = re.compile(r'(?<=[\u4e00-\u9fff\u3000-\u303f」』）】》]),(?=[\u4e00-\u9fff「『（【《])')
_RE_CJK_ASCII_COLON = re.compile(r'(?<=[\u4e00-\u9fff]):(?=[\u4e00-\u9fff])')


def normalize_to_simplified_chinese(text: str) -> str:
    if not text:
        return ""
    return _RE_TRAD_ZHU_ASPECT.sub("着", text.translate(_TRAD_TO_SIMP_TABLE))


def strip_spurious_outer_quotes(translated_text: str, original_text: str = "") -> str:
    """Removes LLM-invented outer quotation marks when the source bubble had no quotes."""
    tr = (translated_text or "").strip()
    if len(tr) < 2:
        return tr
    orig = original_text or ""
    if any(q in orig for q in ('"', '“', '”', '「', '」', '『', '』')):
        return tr
    tr = re.sub(r'[”"]\s*[,，]\s*$', '”', tr)
    for lq, rq in (("“", "”"), ('"', '"')):
        if tr.startswith(lq) and tr.endswith(rq):
            inner = tr[1:-1].strip()
            if inner and (
                lq == rq
                or (inner.count(lq) == inner.count(rq) and (rq not in inner or inner.find(lq) < inner.find(rq)))
            ):
                tr = inner
                break
    if tr.startswith("“") and "”" not in tr:
        tr = tr[1:].strip()
    if tr.endswith("”") and "“" not in tr:
        tr = tr[:-1].strip()
    if tr.startswith('"') and tr.count('"') == 1:
        tr = tr[1:].strip()
    if tr.endswith('"') and tr.count('"') == 1:
        tr = tr[:-1].strip()
    return tr


def sanitize_en_ocr_text(text: str) -> str:
    """
    Strips bogus CJK hallucinations occasionally attached to English manga bubbles by
    multilingual OCR models (e.g. 'AHH 上海市市理局' or '...FEEL YOUNG AGAIN.百事局')
    when the text already contains English letters.
    """
    t = (text or "").strip()
    if not t or not re.search(r'[A-Za-z]', t):
        return t
    if not re.search(r'[\u4e00-\u9fff]', t):
        return t
    cleaned = re.sub(r'[\u4e00-\u9fff]+', ' ', t)
    cleaned = cleaned.replace("ー", "—")
    return re.sub(r'[ \t]{2,}', ' ', cleaned).strip()


DEFAULT_MAX_OCR_FONT_SIZE_PCT = 8.0


def estimate_block_font_size_pct(
    xmin_pct: float,
    ymin_pct: float,
    xmax_pct: float,
    ymax_pct: float,
    text: str = "",
    line_count: int = 1,
    direction: str = "auto",
    lines: Optional[List[Any]] = None,
    img_w: int = 0,
    img_h: int = 0,
) -> float:
    """
    Estimates per-character font size as a percentage of the page short edge
    (page width on portrait manga pages), independent of image resolution.
    Combines line-pitch, physical area-per-character bound (immune to line_count
    undercounting on dense paragraphs), and detector line polygon thickness when available.
    """
    bw_pct = max(0.01, float(xmax_pct) - float(xmin_pct))
    bh_pct = max(0.01, float(ymax_pct) - float(ymin_pct))
    if img_w > 0 and img_h > 0:
        ref_dim = float(min(img_w, img_h))
        bw = (bw_pct / 100.0) * float(img_w) / ref_dim * 100.0
        bh = (bh_pct / 100.0) * float(img_h) / ref_dim * 100.0
    else:
        # Standard portrait manga aspect ratio fallback (~1:1.41)
        bw = bw_pct
        bh = bh_pct * 1.41

    lc = max(1, int(line_count or 1))
    compact = re.sub(r'\s+', '', (text or "").strip())
    n_chars = max(1, len(compact))
    dir_l = (direction or "auto").strip().lower()
    is_vert = (dir_l == "vertical") or (dir_l == "auto" and bh > bw * 1.15)
    is_latin = bool(re.search(r'[A-Za-z]', compact)) and not re.search(
        r'[\u3040-\u9fff\uac00-\ud7af]', compact
    )

    if is_vert:
        line_pitch = bw / lc
        along_pitch = bh / max(1.0, math.ceil(n_chars / lc) * 0.85)
    else:
        line_pitch = bh / lc
        w_factor = 0.55 if is_latin else 0.85
        along_pitch = bw / max(1.0, math.ceil(n_chars / lc) * w_factor)

    cell_factor = 0.55 if is_latin else 0.90
    area_bound = math.sqrt((bw * bh) / max(1.0, n_chars * cell_factor))
    est = min(line_pitch, along_pitch, area_bound)

    if lines and img_w > 0 and img_h > 0:
        try:
            import cv2
            ref_dim = float(min(img_w, img_h))
            thicknesses: List[float] = []
            for ln in lines:
                pts = np.asarray(ln, dtype=np.float32)
                if len(pts) >= 3:
                    (_, _), (s1, s2), _ = cv2.minAreaRect(pts)
                    thick = min(float(s1), float(s2))
                    if thick >= 2.0:
                        thicknesses.append(thick / ref_dim * 100.0)
            if thicknesses:
                poly_est = min(float(np.median(thicknesses)), area_bound)
                est = min(est, poly_est) if len(thicknesses) >= 2 else poly_est
        except Exception:
            pass

    return round(max(0.0, float(est)), 2)


def extract_max_ocr_font_size_pct(
    config: Any, default: float = DEFAULT_MAX_OCR_FONT_SIZE_PCT
) -> float:
    """Extracts configured oversized-font skip threshold (% of page short-edge; 0 = disabled)."""
    raw = None
    if config is not None:
        if isinstance(config, dict):
            ocr_cfg = config.get("ocr")
            if isinstance(ocr_cfg, dict) and ocr_cfg.get("max_font_size_pct") is not None:
                raw = ocr_cfg.get("max_font_size_pct")
            elif config.get("max_font_size_pct") is not None:
                raw = config.get("max_font_size_pct")
        else:
            if hasattr(config, "max_font_size_pct"):
                raw = getattr(config, "max_font_size_pct", None)
            elif hasattr(config, "ocr"):
                raw = getattr(config.ocr, "max_font_size_pct", None)
    try:
        val = float(default if raw is None else raw)
        return max(0.0, val)
    except (TypeError, ValueError):
        return max(0.0, float(default))


def is_block_oversized_font(
    block: Any,
    max_font_size_pct: float = DEFAULT_MAX_OCR_FONT_SIZE_PCT,
    img_w: int = 0,
    img_h: int = 0,
) -> bool:
    """
    Returns True when a block's estimated character size meets or exceeds max_font_size_pct
    (% of page short-edge), indicating giant display/title/SFX lettering that should be
    preserved verbatim (neither translated nor erased). Respects force_erase=True override.
    """
    if max_font_size_pct <= 0.0 or block is None:
        return False
    if img_w > 0 and img_h > 0 and min(img_w, img_h) < 400:
        return False
    if bool(_block_get(block, "force_erase", False)):
        return False
    est = estimate_block_font_size_pct(
        float(_block_get(block, "xmin", 0.0) or 0.0),
        float(_block_get(block, "ymin", 0.0) or 0.0),
        float(_block_get(block, "xmax", 0.0) or 0.0),
        float(_block_get(block, "ymax", 0.0) or 0.0),
        text=str(_block_get(block, "original_text", "") or ""),
        line_count=int(_block_get(block, "line_count", 1) or 1),
        direction=str(_block_get(block, "direction", "auto") or "auto"),
        img_w=img_w,
        img_h=img_h,
    )
    return est >= float(max_font_size_pct)


def classify_spurious_ocr_noise(
    text: str,
    xmin_pct: float,
    ymin_pct: float,
    xmax_pct: float,
    ymax_pct: float,
    crop: Optional[np.ndarray] = None,
) -> Optional[str]:
    """
    Detects unmistakable OCR false positives at the shared post-OCR boundary:
    - Returns 'drop' for margin page numbers (1-3 bare digits at bottom/side edges)
      and microscopic 1-2 char artwork speckles (<1.5% x <1.5% box).
    - Returns 'onomatopoeia' for oversized low-density non-uniform boxes (>=5% page area,
      <=5 chars, not dialogue prose) such as giant hand-drawn SFX or diagram artwork.
    - Returns None for normal text blocks.
    """
    s = (text or "").strip()
    if not s:
        return "drop"
    bw = max(0.0, float(xmax_pct) - float(xmin_pct))
    bh = max(0.0, float(ymax_pct) - float(ymin_pct))
    area_pct = (bw * bh) / 100.0

    # 1. Bare 1-3 digit margin page numbers
    if s.isdigit() and len(s) <= 3 and (ymin_pct >= 90.0 or xmin_pct >= 96.0 or xmax_pct <= 4.0):
        return "drop"

    # 2. Microscopic artwork speckles (<1.5% width AND <1.5% height) with pure punctuation/noise
    if bw < 1.5 and bh < 1.5 and len(s) <= 2:
        if re.fullmatch(r'[・．.,、。«»`~^_\-/:;\\|{}\[\]()<>0-9]+', s):
            return "drop"

    compact = re.sub(r'\s+', '', s)

    # 2b. Dot-matrix / halftone QR noise strings (requires bullet '•' or mixed dot/punct glyphs
    # so uniform multi-dot ellipses like '......', '. . . .', '・・・・・・' are preserved)
    if len(s) >= 6 and re.fullmatch(r'[•·・．.,、。\s]+', s) and ("•" in s or len(set(compact)) >= 2):
        return "drop"

    # 3. Oversized low-density artwork/hand-drawn SFX misdetections (>=5% page area, <=5 chars)
    if area_pct >= 5.0 and len(compact) <= 5 and not is_likely_dialogue_prose(s):
        is_uniform_white_bubble = False
        if crop is not None and crop.size > 0:
            try:
                import cv2
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                hc, wc = gray.shape[:2]
                if hc >= 6 and wc >= 6:
                    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
                    if float(np.median(border)) >= 225.0 and float(np.std(border)) <= 22.0:
                        is_uniform_white_bubble = True
            except Exception:
                pass
        if not is_uniform_white_bubble:
            return "onomatopoeia"

    return None


def post_process_translated_text(
    translated_text: str,
    original_text: str = "",
    target_lang: str = "",
) -> str:
    """
    Safe, lossless post-processing for LLM translation outputs: strips leaked reasoning tags
    and chat template tokens, unrequested outer quotes, circled CJK compat junk, normalizes
    CJK-internal stray ASCII ','/':' to fullwidth, and normalizes Traditional->Simplified
    Chinese when target_lang is Simplified Chinese without touching URLs/times or speaker tags.
    """
    if not translated_text:
        return ""
    t = _RE_THINK_BLOCK.sub("", translated_text)
    t = _RE_CHAT_TOKENS.sub("", t).strip()
    if not _RE_CIRCLED_COMPAT.search(original_text or ""):
        t = _RE_CIRCLED_COMPAT.sub("", t).strip()
    t = strip_spurious_outer_quotes(t, original_text)
    tgt_l = (target_lang or "").lower()
    if tgt_l and any(k in tgt_l for k in ("简", "chs", "zh-cn", "zh_cn", "ch_sim")):
        t = normalize_to_simplified_chinese(t)
    t = _RE_CJK_ASCII_COMMA.sub("，", t)
    orig_s = (original_text or "").strip()
    if not (orig_s and orig_s in t):
        t = _RE_CJK_ASCII_COLON.sub("：", t)
    from app.core.models import dedup_exact_double_phrase
    t = dedup_exact_double_phrase(t)
    t, _ = format_speaker_dialogue(t, original_text)
    return t.strip()


def clean_translation_syntax(
    translated_text: str,
    original_text: str = "",
    target_lang: str = "",
) -> str:
    """
    Cleans up translation post-processing artifacts: strips leaked reasoning tags,
    unrequested outer quotes, circled CJK compat junk, normalizes Simplified Chinese
    when requested, and preserves line-by-line speaker turns.
    """
    if not translated_text:
        return ""

    t = post_process_translated_text(translated_text, original_text, target_lang=target_lang)
    t = re.sub(r'[：:]\s*[\u4e00-\u9fa5a-zA-Z]{1,4}\s*$', '', t)
    t = re.sub(r'[：:;；\-_]\s*$', '', t)

    if "BF" in t:
        t = re.sub(r'\bBF\b', '男朋友', t)
    if "GF" in t:
        t = re.sub(r'\bGF\b', '女朋友', t)

    t, _ = format_speaker_dialogue(t, original_text)
    return t.strip()


from app.core.translation.prompt_templates import (
    normalize_source_lang,
    is_auto_source_lang,
    source_lang_to_ocr_lang,
)


def prioritize_english_routing(
    source_lang: Optional[str] = None,
    image: Optional[np.ndarray] = None,
    sample_text: Optional[str] = None
) -> bool:
    if source_lang:
        norm = normalize_source_lang(source_lang)
        if norm == "en":
            return True
        if norm != "auto":
            return False

    if sample_text:
        latin_words = re.findall(r'[a-zA-Z]{2,}', sample_text)
        cjk_chars = [c for c in sample_text if ('\u4e00' <= c <= '\u9fff') or ('\u3040' <= c <= '\u309f') or ('\u30a0' <= c <= '\u30ff')]
        if len(latin_words) >= 3 and len("".join(latin_words)) > len(cjk_chars) * 2:
            return True
        if len(latin_words) >= 2 and len(cjk_chars) == 0:
            return True

    return False


def post_process_translation_blocks(blocks: List[Any]) -> List[Any]:
    for b in blocks:
        if isinstance(b, dict):
            trans = b.get("translated_text", "")
            orig = b.get("original_text", "")
            if trans:
                b["translated_text"] = clean_translation_syntax(trans, orig)
        elif hasattr(b, "translated_text"):
            trans = getattr(b, "translated_text", "")
            orig = getattr(b, "original_text", "")
            if trans:
                setattr(b, "translated_text", clean_translation_syntax(trans, orig))
    return blocks


def build_ocr_engine_kwargs(
    config: Optional[Dict[str, Any]],
    lang: str,
    is_manual: bool,
    source_lang: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds unified OCREngine initialization keyword arguments from app config dict."""
    cfg = config if isinstance(config, dict) else {}
    ocr_cfg = cfg.get("ocr", {}) if isinstance(cfg.get("ocr"), dict) else {}
    llm_cfg = cfg.get("llm", {}) if isinstance(cfg.get("llm"), dict) else {}

    vlm_fallback = bool(ocr_cfg.get("vlm_fallback", cfg.get("ocr_vlm_fallback", False)))
    vlm_llm_obj = None
    if vlm_fallback:
        from types import SimpleNamespace
        vlm_llm_obj = SimpleNamespace(
            provider=llm_cfg.get("provider", cfg.get("provider", "openai")),
            api_key=llm_cfg.get("api_key", cfg.get("api_key", "")),
            model=llm_cfg.get("model", cfg.get("model", "")),
            endpoint=llm_cfg.get("endpoint", cfg.get("custom_endpoint", "")),
            proxy_url=llm_cfg.get("proxy_url", cfg.get("proxy_url", "")),
        )

    return {
        "engine_type": ocr_cfg.get("engine", cfg.get("ocr_engine", "ctd")),
        "use_gpu": not ocr_cfg.get("force_cpu", False) if "force_cpu" in ocr_cfg else cfg.get("use_gpu", True),
        "lang": lang,
        "enable_ensemble_detection": ocr_cfg.get("ensemble_detection", cfg.get("ocr_ensemble_detection", False)),
        "enable_ensemble_recognition": ocr_cfg.get("ensemble_recognition", cfg.get("ocr_ensemble_recognition", False)),
        "is_manual": is_manual,
        "source_lang": source_lang,
        "rec_mode": ocr_cfg.get("rec_mode", cfg.get("ocr_rec_mode", "smart")),
        "en_recognizer": ocr_cfg.get("en_recognizer", cfg.get("ocr_en_recognizer", "ppocr_v6")),
        "zh_recognizer": ocr_cfg.get("zh_recognizer", cfg.get("ocr_zh_recognizer", "ppocr_v5_server")),
        "ja_recognizer": ocr_cfg.get("ja_recognizer", cfg.get("ocr_ja_recognizer", "manga_ocr")),
        "paddle_ocr_version": ocr_cfg.get("paddle_ocr_version", cfg.get("ocr_paddle_version", "PP-OCRv5")),
        "vlm_fallback": vlm_fallback,
        "vlm_conf_threshold": float(ocr_cfg.get("vlm_conf_threshold", cfg.get("ocr_vlm_conf_threshold", 0.72))),
        "vlm_llm_config": vlm_llm_obj,
        "max_font_size_pct": extract_max_ocr_font_size_pct(cfg),
    }


def _block_get(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def extract_onomatopoeia_mode(config: Any, default: str = "normal") -> str:
    """Extracts normalized onomatopoeia processing mode ('normal' | 'transparent' | 'ignore') from any config shape."""
    raw = None
    if config is None:
        return default
    if isinstance(config, dict):
        style_cfg = config.get("style")
        if isinstance(style_cfg, dict) and style_cfg.get("onomatopoeia_mode") is not None:
            raw = style_cfg.get("onomatopoeia_mode")
        elif config.get("onomatopoeia_mode") is not None:
            raw = config.get("onomatopoeia_mode")
    else:
        if hasattr(config, "onomatopoeia_mode"):
            raw = getattr(config, "onomatopoeia_mode", None)
        elif hasattr(config, "style"):
            raw = getattr(config.style, "onomatopoeia_mode", None)
    val = str(raw or default).strip().lower()
    return val if val in ("normal", "transparent", "ignore") else default


def is_block_ignored_onomatopoeia(block: Any, onomatopoeia_mode: str = "normal") -> bool:
    """Returns True when a block is an onomatopoeia that should be skipped/preserved verbatim."""
    if (onomatopoeia_mode or "normal").strip().lower() != "ignore":
        return False
    btype = str(_block_get(block, "type", "") or "").strip().lower()
    force_erase = bool(_block_get(block, "force_erase", False))
    return btype == "onomatopoeia" and not force_erase


DEFAULT_SKIP_INTERJECTIONS = True

# Separators / non-lexical symbols (deliberately excludes Japanese 'ー' so kana elongations
# inside real words like 'えーっと' or 'だめー' stay attached to their token).
_INTERJ_SEP_RE = re.compile(
    r'[\s\.,、。，．…・!！?？~～〜―—\-♥♡❤💕♪♫★☆◆◇○●◎△▲□■※'
    r'「」『』（）()【】\[\]<>＜＞〈〉《》"\'“”‘’*+/:;]+'
)
_JA_SMALL_VOWEL_MAP = str.maketrans("ぁぃぅぇぉゃゅょゎ", "あいうえおやゆよわ")
_JA_SINGLE_INTERJ = frozenset(
    "あいうえおんはひふへほわやぐくちけげぎぷぶぽぱぴびばべぼむぬよぞざじずど"
)
_JA_MULTI_INTERJ = frozenset({
    "はあ", "はふ", "はう", "はひ", "はへ", "はん", "はわ",
    "ふう", "ふあ", "ふえ", "ふお", "ふは", "ふひ", "ふん", "ふわ",
    "ひい", "ひあ", "ひう", "ひえ", "ひゃ", "ひゃあ", "ひゅ", "ひゅう", "ひょ", "ひょえ", "ひん",
    "ああ", "あう", "あえ", "あお", "あん", "あは", "あひ", "あふ", "あへ", "あほ", "あわ",
    "んあ", "んい", "んう", "んえ", "んお", "んふ", "んむ", "んぐ", "んく", "んは", "んひ", "んちゅ", "んん", "んぎ",
    "うあ", "うい", "うえ", "うお", "うう", "うん", "うわ", "うわあ", "うふ", "うへ", "うぐ", "うぎ", "うひ", "うげ", "うぷ",
    "えあ", "えい", "えう", "ええ", "えお", "えへ", "えふ", "えん", "えぐ",
    "おお", "おう", "おふ", "おほ", "おん", "おえ", "おわ", "おひょ",
    "くう", "くあ", "くふ", "くす", "くひ", "くく", "くくく", "くすくす", "くしゅ",
    "ぐう", "ぐあ", "ぐえ", "ぐふ", "ぐへ", "ぐちゅ", "ぐす", "ぐび",
    "きゃ", "きゃあ", "ぎゃ", "ぎゃあ", "ぎい", "ぎえ", "ぎゅ", "ぎく",
    "わあ", "わい", "わお", "わは", "わふ", "わん",
    "やあ", "やふ", "やん",
    "へえ", "へい", "へう", "へへ", "へふ", "へへへ",
    "ほお", "ほう", "ほえ", "ほへ", "ほほ", "ほほほ", "おほほ",
    "むう", "むふ", "むん", "むふふ",
    "ちゅ", "ちゅう", "ちゅぱ", "ちゅる", "ちゅく", "じゅ", "じゅう", "じゅる", "じゅぽ", "じゅぱ",
    "ぺろ", "れろ", "ぬる", "びく", "ぴく", "どき", "ずき", "ぷしゅ", "ぷは", "ぷはあ", "ぷく", "ぷう", "ぶふ",
    "げほ", "ごほ", "こほん", "けほ", "すん", "ずず", "ぜえ", "ぜい",
    "はは", "ははは", "あはは", "あははは", "うふふ", "ふふ", "ふふふ", "えへへ",
    "けけけ", "げへへ", "にひ", "にひひ", "ひひ", "ひひひ", "うひょ", "あひょ",
    "にゃ", "にゃあ", "にゃん", "みゃ",
    "はあはあ", "ふうふう", "ぜえぜえ", "はふはふ", "あうあう", "あんあん",
    "んあんあ", "んふんふ", "どきどき", "びくびく", "ぷるぷる", "ちゅちゅ",
    "ぺろぺろ", "じゅるじゅる", "ずきずき", "げほげほ", "ごほごほ",
})
_ZH_SINGLE_INTERJ = frozenset(
    "啊嗯唔哈呵嘿哼呼哦噢唉哎诶咦呀哇呃额欸呜嘤咿嘶啧噗咳嗷切"
)
_ZH_MULTI_INTERJ = frozenset({
    "哈啊", "呜哇", "哎呀", "哎哟", "嗯啊", "啊呀", "唔嗯", "噗嗤", "咳咳", "呼啊", "啊啊",
})
_KO_INTERJ = frozenset({
    "아", "어", "응", "음", "으", "흐", "하", "후", "허", "히", "흡", "윽", "악",
    "우", "오", "에", "잉", "엥", "쳇", "흥", "휴", "흣", "앗", "헉", "엉",
    "하아", "흐응", "아아", "으윽", "하하", "호호", "히히", "후우", "크윽", "으아", "끄응", "푸흡",
})
_EN_INTERJ = frozenset({
    "ah", "aah", "oh", "ooh", "uh", "um", "hm", "mm", "m", "eh", "er",
    "ha", "hah", "haha", "hahaha", "hehe", "hehehe", "heh", "huff", "puff",
    "phew", "ugh", "argh", "ack", "eek", "eep", "oof", "ow", "ouch", "aw",
    "wah", "whoa", "woah", "whew", "tsk", "tch", "psh", "pf", "pft", "mph",
    "hmph", "nn", "n", "ng", "ngh", "hn", "hng", "guh", "gah", "bah", "huh",
    "meh", "bleh", "sh", "psst", "z", "zz", "mwah", "pant", "gasp", "sigh", "ahem",
})


def _is_interjection_token(tok: str) -> bool:
    if not tok:
        return True
    if any(c.isdigit() for c in tok):
        return False

    # Pure Japanese kana (including prolonged mark 'ー')
    if all(('\u3040' <= c <= '\u309f') or ('\u30a0' <= c <= '\u30ff') for c in tok):
        hira = "".join(
            chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c
            for c in tok
        )
        if hira in ("いい", "ぱぱ", "ばば", "じじ", "ちち", "やや"):
            return False
        h_clean = hira.replace("ー", "").replace("っ", "")
        if not h_clean:
            return True
        h_dedup = re.sub(r"(.)\1+", r"\1", h_clean)
        h_norm = re.sub(r"(.)\1+", r"\1", h_clean.translate(_JA_SMALL_VOWEL_MAP))
        if len(h_norm) == 1:
            return h_norm in _JA_SINGLE_INTERJ
        if h_norm in _JA_MULTI_INTERJ or h_dedup in _JA_MULTI_INTERJ:
            return True
        m = re.fullmatch(r"(.{1,2})\1{1,3}", h_norm)
        if m:
            unit = m.group(1)
            if (len(unit) == 1 and unit in _JA_SINGLE_INTERJ) or unit in _JA_MULTI_INTERJ:
                return True
        return False

    # Pure CJK ideographs (only explicit modal/interjection characters, never semantic words like 誰/何/好)
    if all('\u4e00' <= c <= '\u9fff' for c in tok):
        dedup = re.sub(r"(.)\1+", r"\1", tok)
        if len(dedup) == 1 and dedup in _ZH_SINGLE_INTERJ:
            return True
        if tok in _ZH_MULTI_INTERJ or dedup in _ZH_MULTI_INTERJ:
            return True
        return False

    # Pure Korean hangul / jamo
    if all(('\uac00' <= c <= '\ud7af') or ('\u3130' <= c <= '\u318f') for c in tok):
        if all(c in "ㅋㅎㅠㅜㅇㄷ" for c in tok):
            return True
        dedup = re.sub(r"(.)\1+", r"\1", tok)
        return tok in _KO_INTERJ or dedup in _KO_INTERJ

    # Pure ASCII Latin interjections (e.g. Ah!, Uh..., Mmm, Hmph, Ugh, Haha)
    if all(('a' <= c <= 'z') or ('A' <= c <= 'Z') for c in tok):
        low = tok.lower()
        collapsed = re.sub(r"(.)\1+", r"\1", low)
        return low in _EN_INTERJ or collapsed in _EN_INTERJ

    return False


def is_interjection_text(text: str) -> bool:
    """
    Returns True when text consists solely of punctuation/symbols or pure vocalizations /
    interjections (single interjection character or interjection + punctuation/elongations,
    e.g. 'あっ', 'はぁ…', 'んっ♥', 'えっ！？', '……', 'Ah!', 'Mmm...'), while returning False
    for genuine spoken dialogue.
    """
    s = (text or "").strip()
    if not s:
        return False
    core = _INTERJ_SEP_RE.sub("", s)
    if not core:
        return True
    tokens = [t for t in _INTERJ_SEP_RE.split(s) if t]
    if not tokens:
        return True
    if len(tokens) > 4 or len(core) > 12:
        return False
    return all(_is_interjection_token(t) for t in tokens)


def extract_skip_interjections(
    config: Any, default: bool = DEFAULT_SKIP_INTERJECTIONS
) -> bool:
    """Extracts skip_interjections boolean from any config shape (defaults to True)."""
    raw = None
    if config is not None:
        if isinstance(config, dict):
            style_cfg = config.get("style")
            if isinstance(style_cfg, dict) and style_cfg.get("skip_interjections") is not None:
                raw = style_cfg.get("skip_interjections")
            elif config.get("skip_interjections") is not None:
                raw = config.get("skip_interjections")
        else:
            if hasattr(config, "skip_interjections"):
                raw = getattr(config, "skip_interjections", None)
            elif hasattr(config, "style") and hasattr(config.style, "skip_interjections"):
                raw = getattr(config.style, "skip_interjections", None)
    return bool(default if raw is None else raw)


def is_block_ignored_interjection(block: Any, skip_interjections: bool = True) -> bool:
    """Returns True when a dialogue/bubble block is a pure interjection that should be preserved verbatim."""
    if not skip_interjections or block is None:
        return False
    if bool(_block_get(block, "force_erase", False)):
        return False
    # Dedicated onomatopoeia blocks are already governed by onomatopoeia_mode (normal/transparent/ignore)
    if str(_block_get(block, "type", "") or "").strip().lower() == "onomatopoeia":
        return False
    orig = str(_block_get(block, "original_text", "") or "").strip()
    if not orig:
        return False
    return is_interjection_text(orig)


_PROP_FORM_SYMBOL_RE = re.compile(r"[□■☐☑✓✔●○◎▪▫▸▹◆◇]")
_PROP_CHECKBOX_CHAR_RE = re.compile(r"^[ロ口回○●□■☑☐✓]$")


def _effective_block_tilt_deg(block: Any) -> float:
    """Returns signed tilt angle in degrees ([-90, 90]) from block.angle or polygon top-edge."""
    ang = float(_block_get(block, "angle", 0.0) or 0.0)
    poly = _block_get(block, "polygon", None) or []
    pang = 0.0
    if len(poly) >= 2:
        try:
            dx = float(poly[1][0]) - float(poly[0][0])
            dy = float(poly[1][1]) - float(poly[0][1])
            if abs(dx) > 1e-3 or abs(dy) > 1e-3:
                raw = math.degrees(math.atan2(dy, dx))
                while raw > 90.0:
                    raw -= 180.0
                while raw < -90.0:
                    raw += 180.0
                if abs(abs(raw) - 90.0) < 3.0:
                    raw = 0.0
                pang = raw
        except Exception:
            pang = 0.0
    return ang if abs(ang) >= abs(pang) else pang


def _block_font_size_pct_for_prop(block: Any, img_w: int = 0, img_h: int = 0) -> float:
    fs = float(_block_get(block, "font_size_pct", 0.0) or 0.0)
    if fs > 0.0:
        return fs
    return estimate_block_font_size_pct(
        float(_block_get(block, "xmin", 0.0) or 0.0),
        float(_block_get(block, "ymin", 0.0) or 0.0),
        float(_block_get(block, "xmax", 0.0) or 0.0),
        float(_block_get(block, "ymax", 0.0) or 0.0),
        text=str(_block_get(block, "original_text", "") or ""),
        line_count=int(_block_get(block, "line_count", 1) or 1),
        direction=str(_block_get(block, "direction", "auto") or "auto"),
        img_w=img_w,
        img_h=img_h,
    )


def detect_in_scene_prop_block_indices(
    blocks: Optional[List[Any]],
    img_w: int = 0,
    img_h: int = 0,
) -> set:
    """
    Detects indices of text blocks belonging to in-scene printed props — such as held sheets,
    questionnaires, tables, forms, or book/newspaper pages drawn inside a manga panel —
    so they are preserved verbatim (skipped by OCR, translation, erasure, and typesetting)
    while keeping genuine dialogue bubbles (even bubbles overlapping a prop) intact.

    Respects `force_erase=True` manual overrides.
    """
    if not blocks or len(blocks) < 2:
        return set()

    n = len(blocks)
    xmins = [float(_block_get(b, "xmin", 0.0) or 0.0) for b in blocks]
    ymins = [float(_block_get(b, "ymin", 0.0) or 0.0) for b in blocks]
    xmaxs = [float(_block_get(b, "xmax", 0.0) or 0.0) for b in blocks]
    ymaxs = [float(_block_get(b, "ymax", 0.0) or 0.0) for b in blocks]
    angs = [_effective_block_tilt_deg(b) for b in blocks]
    fss = [_block_font_size_pct_for_prop(b, img_w=img_w, img_h=img_h) for b in blocks]
    dirs = [str(_block_get(b, "direction", "auto") or "auto").strip().lower() for b in blocks]
    txts = [str(_block_get(b, "original_text", "") or "").strip() for b in blocks]
    lcs = [int(_block_get(b, "line_count", 1) or 1) for b in blocks]
    types = [str(_block_get(b, "type", "bubble") or "bubble").strip().lower() for b in blocks]
    forced = [bool(_block_get(b, "force_erase", False)) for b in blocks]

    def _box_gaps(i: int, j: int) -> Tuple[float, float, float]:
        gx = max(0.0, max(xmins[i] - xmaxs[j], xmins[j] - xmaxs[i]))
        gy = max(0.0, max(ymins[i] - ymaxs[j], ymins[j] - ymaxs[i]))
        return math.hypot(gx, gy), gx, gy

    upright_vert = [
        i for i in range(n)
        if dirs[i] == "vertical" and abs(angs[i]) < 10.0 and fss[i] >= 1.1 and types[i] != "onomatopoeia"
    ]
    upright_all = [
        i for i in range(n)
        if abs(angs[i]) < 10.0 and fss[i] >= 1.1 and types[i] != "onomatopoeia"
    ]
    ref_pool = upright_vert if len(upright_vert) >= 3 else upright_all
    if ref_pool:
        ref_fs = float(np.median([fss[i] for i in ref_pool]))
    else:
        pos_fss = [f for f in fss if f > 0.0]
        ref_fs = float(np.median(pos_fss)) if pos_fss else 2.0

    flagged: set = set()

    # Mode 1: Oblique held paper / book / questionnaire / table cluster (|angle| >= 14 deg)
    oblique_idx = [
        i for i in range(n)
        if abs(angs[i]) >= 14.0 and not forced[i] and types[i] != "onomatopoeia"
    ]
    if len(oblique_idx) >= 2:
        visited: set = set()
        for seed in oblique_idx:
            if seed in visited:
                continue
            comp: List[int] = []
            queue = [seed]
            visited.add(seed)
            while queue:
                u = queue.pop()
                comp.append(u)
                for v in oblique_idx:
                    if v not in visited and _box_gaps(u, v)[0] <= 7.0:
                        visited.add(v)
                        queue.append(v)
            if len(comp) < 2:
                continue
            c_angs = [angs[i] for i in comp]
            c_fss = [fss[i] for i in comp if fss[i] > 0.0]
            med_fs = float(np.median(c_fss)) if c_fss else 2.0
            best_plane = max(sum(1 for a in c_angs if abs(a - a0) <= 16.0) for a0 in c_angs)
            form_hits = sum(
                1 for i in comp
                if _PROP_FORM_SYMBOL_RE.search(txts[i]) or _PROP_CHECKBOX_CHAR_RE.match(txts[i])
            )
            total_chars = sum(len(re.sub(r"\s+", "", txts[i])) for i in comp)
            is_small_print = (med_fs <= 1.75) and (len(ref_pool) == 0 or med_fs <= ref_fs * 0.85)
            hit_3plus = best_plane >= 3 and is_small_print and (total_chars >= 20 or form_hits >= 1)
            hit_2book = (
                len(comp) == 2
                and abs(c_angs[0] - c_angs[1]) <= 12.0
                and med_fs <= 1.45
                and (len(ref_pool) == 0 or med_fs <= ref_fs * 0.72)
                and total_chars >= 36
                and (all(lcs[i] >= 2 for i in comp) or form_hits >= 1)
            )
            if hit_3plus or hit_2book:
                cx1 = min(xmins[i] for i in comp)
                cy1 = min(ymins[i] for i in comp)
                cx2 = max(xmaxs[i] for i in comp)
                cy2 = max(ymaxs[i] for i in comp)
                # Absorb tiny / 1-char stray fragments strictly enclosed inside the tilted prop hull
                for j in range(n):
                    if j not in comp and not forced[j]:
                        mx = 0.5 * (xmins[j] + xmaxs[j])
                        my = 0.5 * (ymins[j] + ymaxs[j])
                        compact_j = re.sub(r"\s+", "", txts[j])
                        if cx1 <= mx <= cx2 and cy1 <= my <= cy2 and (
                            (fss[j] <= 1.25 and len(compact_j) <= 4)
                            or (len(compact_j) <= 1 and fss[j] <= max(2.2, ref_fs * 1.05))
                        ):
                            comp.append(j)
                flagged.update(comp)

    # Mode 2: Compact horizontal table / form / printed-sheet cluster
    horiz_idx = [
        i for i in range(n)
        if i not in flagged and dirs[i] == "horizontal" and not forced[i] and types[i] != "onomatopoeia"
    ]
    if len(horiz_idx) >= 4:
        visited = set()
        for seed in horiz_idx:
            if seed in visited:
                continue
            comp = []
            queue = [seed]
            visited.add(seed)
            while queue:
                u = queue.pop()
                comp.append(u)
                for v in horiz_idx:
                    if v not in visited:
                        _, gx, gy = _box_gaps(u, v)
                        if gx <= 8.0 and gy <= 4.5:
                            visited.add(v)
                            queue.append(v)
            if len(comp) < 4:
                continue
            cx1 = min(xmins[i] for i in comp)
            cy1 = min(ymins[i] for i in comp)
            cx2 = max(xmaxs[i] for i in comp)
            cy2 = max(ymaxs[i] for i in comp)
            area_pct = (cx2 - cx1) * (cy2 - cy1) / 100.0
            c_fss = [fss[i] for i in comp if fss[i] > 0.0]
            med_fs = float(np.median(c_fss)) if c_fss else 2.0
            side_by_side_pairs = 0
            for a_i in range(len(comp)):
                ia = comp[a_i]
                ha = max(0.1, ymaxs[ia] - ymins[ia])
                for b_i in range(a_i + 1, len(comp)):
                    ib = comp[b_i]
                    hb = max(0.1, ymaxs[ib] - ymins[ib])
                    y_ov = min(ymaxs[ia], ymaxs[ib]) - max(ymins[ia], ymins[ib])
                    x_gap = max(xmins[ia] - xmaxs[ib], xmins[ib] - xmaxs[ia])
                    if (y_ov / min(ha, hb)) >= 0.25 and x_gap > 0.2:
                        side_by_side_pairs += 1
            coherent_tilt = max(
                sum(1 for i in comp if angs[i] >= 3.5),
                sum(1 for i in comp if angs[i] <= -3.5),
            )
            form_hits = sum(
                1 for i in comp
                if _PROP_FORM_SYMBOL_RE.search(txts[i]) or _PROP_CHECKBOX_CHAR_RE.match(txts[i])
            )
            hit_vert_page = (
                len(upright_vert) >= 3
                and area_pct <= 30.0
                and med_fs <= 1.75
                and med_fs <= ref_fs * 0.92
                and (side_by_side_pairs >= 2 or coherent_tilt >= 3 or form_hits >= 2)
            )
            hit_any_table = (
                len(comp) >= 5
                and area_pct <= 25.0
                and med_fs <= 1.35
                and med_fs <= ref_fs * 0.72
                and side_by_side_pairs >= 3
                and form_hits >= 2
            )
            if hit_vert_page or hit_any_table:
                flagged.update(comp)

    # Mode 3: Upright dense micro-print vertical book / newspaper page cluster inside a manga panel
    if len(upright_vert) >= 3 and ref_fs >= 1.70:
        micro_vert = [
            i for i in range(n)
            if i not in flagged
            and dirs[i] == "vertical"
            and 0.0 < fss[i] <= min(1.05, ref_fs * 0.55)
            and not forced[i]
            and types[i] != "onomatopoeia"
        ]
        if len(micro_vert) >= 4:
            visited = set()
            for seed in micro_vert:
                if seed in visited:
                    continue
                comp = []
                queue = [seed]
                visited.add(seed)
                while queue:
                    u = queue.pop()
                    comp.append(u)
                    for v in micro_vert:
                        if v not in visited and _box_gaps(u, v)[0] <= 5.5:
                            visited.add(v)
                            queue.append(v)
                if len(comp) < 4:
                    continue
                cx1 = min(xmins[i] for i in comp)
                cy1 = min(ymins[i] for i in comp)
                cx2 = max(xmaxs[i] for i in comp)
                cy2 = max(ymaxs[i] for i in comp)
                area_pct = (cx2 - cx1) * (cy2 - cy1) / 100.0
                total_chars = sum(len(re.sub(r"\s+", "", txts[i])) for i in comp)
                if area_pct <= 25.0 and total_chars >= 24:
                    flagged.update(comp)

    return flagged


def partition_render_blocks(
    blocks: Optional[List[Any]],
    onomatopoeia_mode: str = "normal",
    max_font_size_pct: float = 0.0,
    img_w: int = 0,
    img_h: int = 0,
    skip_interjections: bool = False,
    skip_in_scene_props: bool = True,
) -> Tuple[List[Any], List[Any]]:
    """Splits blocks into (active_render_blocks, ignored_blocks) for ignored SFX, interjections, oversized fonts, or in-scene table/book props."""
    blk_list = list(blocks or [])
    prop_indices = (
        detect_in_scene_prop_block_indices(blk_list, img_w=img_w, img_h=img_h)
        if skip_in_scene_props else set()
    )
    active: List[Any] = []
    ignored: List[Any] = []
    for idx, b in enumerate(blk_list):
        if (
            idx in prop_indices
            or is_block_ignored_onomatopoeia(b, onomatopoeia_mode)
            or (skip_interjections and is_block_ignored_interjection(b, skip_interjections))
            or (max_font_size_pct > 0.0 and is_block_oversized_font(b, max_font_size_pct, img_w=img_w, img_h=img_h))
        ):
            ignored.append(b)
        else:
            active.append(b)
    return active, ignored


def prepare_render_base(
    base_img: Optional[np.ndarray],
    original_img: Optional[np.ndarray],
    active_blocks: List[Any],
    ignored_blocks: List[Any],
) -> Optional[np.ndarray]:
    """Restores original pixels onto a copy of erased base_img for ignored onomatopoeia blocks."""
    if base_img is None or not ignored_blocks or original_img is None or base_img is original_img:
        return base_img
    from app.core.inpaint.restore_helper import restore_block_pixels
    render_base = base_img.copy()
    for ig_b in ignored_blocks:
        render_base = restore_block_pixels(
            original_img=original_img,
            erased_img=render_base,
            deleted_block=ig_b,
            remaining_blocks=active_blocks,
            padding=4,
        )
    return render_base


_EN_DIALOGUE_FUNCTION_WORDS = frozenset({
    "I", "YOU", "ME", "HE", "SHE", "WE", "THEY", "US", "HIM", "HER",
    "MY", "YOUR", "OUR", "HIS", "THEIR", "ITS", "IT", "IS", "ARE", "WAS",
    "WERE", "AM", "BE", "DO", "DOES", "DID", "CAN", "COULD", "WILL", "WOULD",
    "SHOULD", "HAVE", "HAS", "HAD", "THE", "AN", "THIS", "THAT", "THESE",
    "THOSE", "WHAT", "WHO", "WHY", "HOW", "WHERE", "WHEN", "NOT", "FOR",
    "WITH", "FROM", "INTO",
})


def is_likely_dialogue_prose(text: str) -> bool:
    """
    Returns True when recognized text exhibits unmistakable dialogue/narration structure
    (speaker tags, quotes, sentence punctuation, multi-word prose, or CJK sentence text)
    so OCR aspect heuristics or LLM fallback never misclassify spoken subtitles as SFX.
    """
    s = (text or "").strip()
    if not s:
        return False

    for ln in s.splitlines():
        if SPEAKER_LINE_RE.match(ln.strip()):
            return True

    if any(q in s for q in ('"', "“", "”", "「", "」", "『", "』")):
        return True

    no_ellipsis = re.sub(r"\.{2,}|…+", "", s)
    if any(ch in no_ellipsis for ch in (",", ";", ":", "。", "、", "，", "；", "：")):
        return True
    if re.search(r"[A-Za-z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]{2,}\s*\.", no_ellipsis):
        return True

    latin_words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", s)
    if latin_words:
        if any("'" in w for w in latin_words):
            return True
        has_lower = any(any(c.islower() for c in w) for w in latin_words)
        alnum_tokens = re.findall(r"[A-Za-z0-9']+", s)
        if len(alnum_tokens) >= 2 and has_lower:
            return True
        if len(latin_words) == 1 and has_lower and len(latin_words[0]) >= 8 and not re.search(r"(.)\1\1", latin_words[0], re.I):
            return True
        upper_words = [w.upper() for w in latin_words]
        distinct_upper = set(upper_words)
        if len(distinct_upper) >= 3:
            return True
        if len(distinct_upper) >= 2 and any(w in _EN_DIALOGUE_FUNCTION_WORDS for w in distinct_upper):
            return True

    hanzi = re.findall(r"[\u4e00-\u9fff]", s)
    hira = re.findall(r"[\u3040-\u309f]", s)
    kata = re.findall(r"[\u30a0-\u30ff]", s)
    if len(set(hanzi)) >= 2 and hira:
        return True
    if len(set(hanzi)) >= 5 or (len(hanzi) >= 6 and len(set(hanzi)) >= 4):
        return True
    if len(hira) >= 7 and len(set(hira)) >= 5 and len(hira) > len(kata):
        return True

    hangul = re.findall(r"[\uac00-\ud7af]", s)
    if hangul:
        hangul_tokens = [tok for tok in re.split(r"\s+", s) if re.search(r"[\uac00-\ud7af]", tok)]
        if len(set(hangul_tokens)) >= 2 or (len(hangul) >= 7 and len(set(hangul)) >= 5):
            return True

    return False


def heal_mislabeled_onomatopoeia_blocks(blocks: Optional[List[Any]]) -> List[Any]:
    """Repairs untranslated cached dialogue prose blocks that were wrongly saved as 'onomatopoeia'."""
    for b in (blocks or []):
        btype = str(_block_get(b, "type", "") or "").strip().lower()
        trans = str(_block_get(b, "translated_text", "") or "").strip()
        orig = str(_block_get(b, "original_text", "") or "")
        if btype == "onomatopoeia" and not trans and is_likely_dialogue_prose(orig):
            if isinstance(b, dict):
                b["type"] = "bubble"
            else:
                b.type = "bubble"
    return blocks or []
