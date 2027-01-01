
"""
Text Cleaner
============

Responsible for cleaning and normalizing extracted document text
before it is passed to the text splitting component.

Supported operations:
    - Normalize line endings
    - Remove unwanted control characters
    - Normalize whitespace
    - Remove excessive blank lines
    - Validate extracted text
"""

import logging
import re
import unicodedata

from typing import Final


# ==========================================================
# LOGGER CONFIGURATION
# ==========================================================

logger = logging.getLogger(__name__)


# ==========================================================
# CUSTOM EXCEPTIONS
# ==========================================================

class TextCleaningError(Exception):
    """Base exception for text cleaning failures."""


class InvalidTextError(TextCleaningError):
    """Raised when the input text is invalid."""


class EmptyTextError(TextCleaningError):
    """Raised when text is empty after cleaning."""


# ==========================================================
# TEXT CLEANER
# ==========================================================

class TextCleaner:
    """
    Cleans and normalizes extracted document text.

    This class preserves meaningful text, punctuation,
    paragraph boundaries and common document formatting.
    """

    MAX_CONSECUTIVE_NEWLINES: Final[int] = 2

    # Control characters that should not be present in normal text.
    CONTROL_CHARACTERS_PATTERN: Final[re.Pattern] = re.compile(
        r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]"
    )

    # Multiple spaces and tabs.
    EXTRA_SPACES_PATTERN: Final[re.Pattern] = re.compile(
        r"[^\S\n]+"
    )

    # Three or more consecutive newlines.
    EXCESSIVE_NEWLINES_PATTERN: Final[re.Pattern] = re.compile(
        r"\n{3,}"
    )

    def clean_text(self, text: str) -> str:
        """
        Execute the complete text cleaning process.

        Args:
            text: Raw text extracted from a document.

        Returns:
            Cleaned and normalized text.

        Raises:
            InvalidTextError: If input is not a string.
            EmptyTextError: If no usable text remains.
            TextCleaningError: If cleaning fails.
        """

        self.validate_text(text)

        try:
            cleaned_text = text

            cleaned_text = self.normalize_unicode(cleaned_text)

            cleaned_text = self.normalize_newlines(cleaned_text)

            cleaned_text = self.remove_unwanted_characters(
                cleaned_text
            )

            cleaned_text = self.remove_extra_whitespace(
                cleaned_text
            )

            cleaned_text = self.remove_excessive_blank_lines(
                cleaned_text
            )

            cleaned_text = cleaned_text.strip()

            if not cleaned_text:
                raise EmptyTextError(
                    "No usable text remains after cleaning."
                )

            logger.info(
                "Text cleaning completed",
                extra={
                    "original_length": len(text),
                    "cleaned_length": len(cleaned_text),
                },
            )

            return cleaned_text

        except TextCleaningError:
            raise

        except Exception as exc:
            logger.exception("Unexpected text cleaning error")

            raise TextCleaningError(
                "Failed to clean document text."
            ) from exc

    def validate_text(self, text: str) -> None:
        """
        Validate the incoming text.

        Args:
            text: Raw document text.

        Returns:
            None.

        Raises:
            InvalidTextError: If the input is not a string.
            EmptyTextError: If the input is empty.
        """

        if not isinstance(text, str):
            raise InvalidTextError(
                "Input must be a string."
            )

        if not text.strip():
            raise EmptyTextError(
                "Input text cannot be empty."
            )

    def normalize_unicode(self, text: str) -> str:
        """
        Normalize Unicode characters into a consistent representation.

        NFC normalization helps ensure visually equivalent characters
        use a consistent Unicode representation.

        Args:
            text: Raw document text.

        Returns:
            Unicode-normalized text.
        """

        return unicodedata.normalize("NFC", text)

    def normalize_newlines(self, text: str) -> str:
        """
        Convert Windows and old Mac line endings into Unix line endings.

        Windows: \\r\\n
        Old Mac: \\r
        Unix: \\n

        Args:
            text: Raw document text.

        Returns:
            Text with consistent line endings.
        """

        return text.replace("\r\n", "\n").replace("\r", "\n")

    def remove_unwanted_characters(self, text: str) -> str:
        """
        Remove unwanted control characters.

        Normal tabs and line breaks are preserved.

        Args:
            text: Document text.

        Returns:
            Text without unwanted control characters.
        """

        return self.CONTROL_CHARACTERS_PATTERN.sub("", text)

    def remove_extra_whitespace(self, text: str) -> str:
        """
        Remove unnecessary spaces and tabs.

        Spaces inside meaningful text are preserved.

        Args:
            text: Document text.

        Returns:
            Text with normalized whitespace.
        """

        return self.EXTRA_SPACES_PATTERN.sub(" ", text)

    def remove_excessive_blank_lines(self, text: str) -> str:
        """
        Limit excessive consecutive blank lines.

        Two newline characters are retained to preserve
        paragraph separation.

        Args:
            text: Document text.

        Returns:
            Text with normalized paragraph spacing.
        """

        return self.EXCESSIVE_NEWLINES_PATTERN.sub(
            "\n\n",
            text,
        )