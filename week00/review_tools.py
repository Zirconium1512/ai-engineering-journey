"""Small helpers for working with hotel reviews."""

POSITIVE_THRESHOLD = 4          # a constant (capitals = "don't change this")

def clean_words(text: str) -> list[str]:
    """Return lowercase words without commas or full stops."""
    return text.replace(",", "").replace(".", "").lower().split()

def is_positive(rating: int) -> bool:
    """Return True if the rating meets the positive threshold."""
    return rating >= POSITIVE_THRESHOLD

if __name__ == "__main__":                    # True only when this file is run directly
    print(clean_words("Test, text."))         # runs for `python review_tools.py`
    print(is_positive(3))                                          # skipped for `import review_tools`