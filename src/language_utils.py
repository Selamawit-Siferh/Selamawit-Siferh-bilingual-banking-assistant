"""Amharic & English language detection, Ethiopic script normalization, and code-switch handling.

Handles key orthographic realities of Amharic (Ge'ez / Ethiopic script U+1200–U+137F):
1. Homophone normalization (e.g., ሀ/ሐ/ኀ -> ሀ, ሰ/ሠ -> ሰ, አ/ዐ -> አ, ጸ/ፀ -> ጸ) which reduces
   lexical sparsity in banking chats where users write words like ሂሳብ/ሒሳብ or ሰራ/ሠራ interchangeably.
2. Detection of Ethiopic script, English, Romanized Amharic ("Amharlish"), and code-switched inputs.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Ethiopic Unicode block: U+1200 to U+137F (plus Ethiopic Supplement/Extended)
ETHIOPIC_CHAR_RE = re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")

# Common Romanized Amharic ("Amharlish") banking & conversational tokens
ROMANIZED_AMHARIC_MARKERS = {
    "ebakwo", "ebakih", "ebakish", "selam", "tenayistilign", "ameseginalehu",
    "birr", "hisab", "hisabe", "genzeb", "genzebe", "carde", "karde",
    "teftobignal", "tefa", "tesereke", "teserko", "resahu", "aresahu",
    "aldersm", "alderesem", "ayseram", "alseram", "tezegto", "tezegtual",
    "tekenes", "tekenesebign", "watew", "watebign", "yagdu", "yagdulign",
    "likeyir", "mekeyer", "asmesegnal", "endiet", "endet", "min", "lemin",
    "yehone", "yaderekut", "yelakut", "yetelake", "balebet", "melisulign",
    "felligalehu", "efeligalehu", "achil", "alchalkum", "betam", "wediya",
    "ahu", "ahun", "zemen", "dashen", "telebirr", "cbe", "awash", "abyssinia",
    "argulign", "adirgulign", "sile", "kefiyaw", "kefya", "zerefa",
    "banke", "akawunt", "pasword", "pinen", "silekefelku", "hulet", "gize",
    "mels", "tolo", "yikerta", "mender", "qeyir", "keyir", "zegulign",
    "masgebat", "mawutat", "maswered", "kefelku", "teqenese", "alkefelkum",
}

# Ethiopic homophone normalization map (order-preserving across 7 fidel vowels)
# Maps ሐ-series -> ሀ-series, ኀ-series -> ሀ-series, ሠ-series -> ሰ-series,
# ዐ-series -> አ-series, ፀ-series -> ጸ-series
_HOMOPHONE_GROUPS = [
    ("ሐሑሒሓሔሕሖ", "ሀሁሂሃሄህሆ"),
    ("ኀኁኂኃኄኅኆ", "ሀሁሂሃሄህሆ"),
    ("ሠሡሢሣሤሥሦ", "ሰሱሲሳሴስሶ"),
    ("ዐዑዒዓዔዕዖ", "አኡኢኣኤእኦ"),
    ("ፀፁፂፃፄፅፆ", "ጸጹጺጻጼጽጾ"),
]

_ETHIOPIC_TRANS_TABLE = str.maketrans(
    "".join(src for src, _ in _HOMOPHONE_GROUPS),
    "".join(dst for _, dst in _HOMOPHONE_GROUPS),
)

# Ethiopic punctuation normalization (። ፣ ፤ ፥ ፦ -> space/ASCII punctuation)
_ETHIOPIC_PUNCT_RE = re.compile(r"[።፣፤፥፦፧፨]+")


@dataclass(frozen=True)
class LanguageProfile:
    """Detected language and script composition for an incoming user message."""

    primary_language: str   # "am" | "en" | "am_en" (code-switched)
    script: str             # "ethiopic" | "latin_english" | "latin_amharic" | "code_switched"
    ethiopic_ratio: float
    latin_ratio: float
    romanized_amharic_hits: int
    response_language: str  # "am" | "en" (language the assistant should reply in)


def normalize_amharic(text: str) -> str:
    """Normalize Ethiopic homophones, punctuation, and whitespace for robust matching."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ETHIOPIC_TRANS_TABLE)
    text = _ETHIOPIC_PUNCT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_for_matching(text: str) -> str:
    """Lowercase and normalize both English and Amharic text for lexical/rule matching."""
    return normalize_amharic(text).lower()


def detect_language(text: str) -> LanguageProfile:
    """Detect whether user input is Amharic (Ethiopic), English, Romanized Amharic, or code-switched."""
    if not text or not text.strip():
        return LanguageProfile(
            primary_language="en",
            script="latin_english",
            ethiopic_ratio=0.0,
            latin_ratio=0.0,
            romanized_amharic_hits=0,
            response_language="en",
        )

    ethiopic_chars = len(ETHIOPIC_CHAR_RE.findall(text))
    latin_chars = len(LATIN_CHAR_RE.findall(text))
    total_alpha = max(ethiopic_chars + latin_chars, 1)

    ethiopic_ratio = ethiopic_chars / total_alpha
    latin_ratio = latin_chars / total_alpha

    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    romanized_hits = sum(1 for tok in tokens if tok in ROMANIZED_AMHARIC_MARKERS)

    # Pure or predominantly Ethiopic script
    if ethiopic_chars >= 2 and latin_ratio < 0.25:
        return LanguageProfile(
            primary_language="am",
            script="ethiopic",
            ethiopic_ratio=ethiopic_ratio,
            latin_ratio=latin_ratio,
            romanized_amharic_hits=romanized_hits,
            response_language="am",
        )

    # Mixed Ethiopic + Latin (code-switched)
    if ethiopic_chars >= 2 and latin_ratio >= 0.25:
        return LanguageProfile(
            primary_language="am_en",
            script="code_switched",
            ethiopic_ratio=ethiopic_ratio,
            latin_ratio=latin_ratio,
            romanized_amharic_hits=romanized_hits,
            response_language="am",
        )

    # Pure Latin script, check for Romanized Amharic / Amharlish
    if romanized_hits >= 2 or (romanized_hits >= 1 and len(tokens) <= 4):
        script_type = "latin_amharic" if romanized_hits >= max(2, len(tokens) // 2) else "code_switched"
        return LanguageProfile(
            primary_language="am_en" if script_type == "code_switched" else "am",
            script=script_type,
            ethiopic_ratio=ethiopic_ratio,
            latin_ratio=latin_ratio,
            romanized_amharic_hits=romanized_hits,
            response_language="am",
        )

    return LanguageProfile(
        primary_language="en",
        script="latin_english",
        ethiopic_ratio=ethiopic_ratio,
        latin_ratio=latin_ratio,
        romanized_amharic_hits=romanized_hits,
        response_language="en",
    )
