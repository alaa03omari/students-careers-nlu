import re
import unicodedata

def remove_diacritics(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)

    result = "".join(
        char for char in normalized
        if unicodedata.category(char) != "Mn"
    )

    return result

def remove_tatweel(text: str) -> str:
    return text.replace("ـ", "")

def normalize_alef(text: str) -> str:
    return re.sub(r"[أإآ]", "ا", text)

def clean_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def normalize_text(text: str) -> str:
    text = remove_diacritics(text)
    text = remove_tatweel(text)
    text = normalize_alef(text)
    text = clean_spaces(text)

    return text
