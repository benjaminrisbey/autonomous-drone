"""Web pages that work as one file, with no server: a template with the data it shows written in."""

import json
from pathlib import Path
from typing import Any


def filled(template: Path, **data: Any) -> str:
    """The template, with `/*NAME*/ null` in its script replaced by the data of that name."""
    page = template.read_text(encoding="utf-8")
    for name, value in data.items():
        slot = f"/*{name}*/ null"
        if page.count(slot) != 1:
            raise ValueError(f"{template} should have one place for {name}")
        # Text with "</script>" in it would end the script.
        text = json.dumps(value, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
        page = page.replace(slot, text)
    return page
