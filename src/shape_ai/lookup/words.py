"""Make texts comparable."""

import re
import unicodedata


def simple(text: str) -> str:
    """Small letters without accents or punctuation, to compare "Pokémon" with "POKEMON"."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(re.findall(r"[a-z0-9]+", plain.replace("'", "")))
