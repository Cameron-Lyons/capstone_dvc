"""Census Bureau API authentication helpers (stdlib only)."""

from __future__ import annotations

import os


def get_census_api_key() -> str:
    """Return the Census API key from CENSUS_API_KEY; never hardcode it in source."""
    key = os.environ.get("CENSUS_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "Set CENSUS_API_KEY to your Census Bureau API key "
            "(https://api.census.gov/data/key_signup.html). "
            "Do not hardcode the key in source."
        )
    return key
