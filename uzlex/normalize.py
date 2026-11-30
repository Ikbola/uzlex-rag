"""Script + apostrophe normalization: one retrieval key for Latin and Cyrillic Uzbek."""
import re

_APOS = re.compile(r"[ʻʼ'’‘`´ʹ]")
_E_AFTER = set("аеёиоуўэюяъь")  # "е" after these (or at word start) is "ye"
_VOWELS = set("аеёиоуўэюяы")    # "ц" after a vowel is "ts", after a consonant "s"

# Loanwords where official Latin spelling differs from letter-by-letter transliteration.
# Found empirically from Latin/Cyrillic twin documents (Step 5 mismatch list).
_LOAN = [("сентябр", "sentabr"), ("октябр", "oktabr"), ("бюджет", "budjet")]

_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ё": "yo", "ж": "j",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n",
    "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": "x", "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "'",
    "ь": "", "ы": "i", "э": "e", "ю": "yu", "я": "ya",
    "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
}


def cyr_to_lat(text: str) -> str:
    text = text.lower()
    for src, dst in _LOAN:
        text = text.replace(src, dst)
    out, prev = [], ""
    for ch in text:
        if ch == "е":
            out.append("ye" if (not prev.isalpha() or prev in _E_AFTER) else "e")
        elif ch == "ц":
            out.append("ts" if prev in _VOWELS else "s")
        else:
            out.append(_MAP.get(ch, ch))
        prev = ch
    return "".join(out)


def retrieval_key(text: str) -> str:
    return _APOS.sub("", cyr_to_lat(text))


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", retrieval_key(text))
