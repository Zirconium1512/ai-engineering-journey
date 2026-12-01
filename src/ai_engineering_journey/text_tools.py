"""Text helpers shared across all lessons."""

def clean_words(text: str) -> list[str]:
    """Return lowercase words without commas or full stops."""
    return text.replace(",", "").replace(".", "").lower().split()