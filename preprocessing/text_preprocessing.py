"""
Malayalam Text Preprocessing Module
Performs Unicode normalization, cleans OCR noise, handles ZWNJ/ZWJ characters,
whitespace normalization, and preserves Malayalam and code-mixed Malayalam-English characters.
"""

import re
import unicodedata


class MalayalamTextPreprocessor:
    """
    Clean and normalize Malayalam text while preserving linguistic integrity,
    vowel signs (matras), virama (chandrakkala), chillu characters, and code-mixed English words.
    """

    # Malayalam Unicode block: U+0D00 to U+0D7F
    # Malayalam Range: ഀ-ൿ
    MALAYALAM_RANGE = r"\u0D00-\u0D7F"
    
    # Common OCR noise characters that appear inside meme text
    OCR_NOISE_PATTERN = re.compile(r"[|`~^_{}\\]+")
    
    # Repeated punctuation reduction (e.g. "????" -> "?")
    REPEATED_PUNCT = re.compile(r"([!?.,])\1+")
    
    # Whitespace normalization
    MULTIPLE_SPACES = re.compile(r"\s+")

    def __init__(self, remove_urls: bool = True, preserve_emojis: bool = True):
        self.remove_urls = remove_urls
        self.preserve_emojis = preserve_emojis
        self.url_pattern = re.compile(r"https?://\S+|www\.\S+")

    def clean(self, text: str) -> str:
        """
        Main text cleaning pipeline.

        Args:
            text (str): Raw input text or OCR extracted string.

        Returns:
            str: Cleaned, normalized Malayalam/code-mixed text.
        """
        if not text or not isinstance(text, str):
            return ""

        # 1. Unicode Normalization (NFC preserves composed Malayalam matras)
        text = unicodedata.normalize("NFC", text)

        # 2. Strip URLs if present
        if self.remove_urls:
            text = self.url_pattern.sub(" ", text)

        # 3. Remove OCR noise symbols
        text = self.OCR_NOISE_PATTERN.sub(" ", text)

        # 4. Collapse repeated punctuation
        text = self.REPEATED_PUNCT.sub(r"\1", text)

        # 5. Normalize whitespace (tabs, newlines, multi-spaces)
        text = self.MULTIPLE_SPACES.sub(" ", text).strip()

        # 6. Fallback if text is entirely whitespace or empty
        if not text:
            return ""

        return text

    def is_malayalam_present(self, text: str) -> bool:
        """Checks if text contains any Malayalam Unicode character."""
        for char in text:
            if "\u0D00" <= char <= "\u0D7F":
                return True
        return False
