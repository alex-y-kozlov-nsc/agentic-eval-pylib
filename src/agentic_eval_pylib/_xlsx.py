"""Cell helpers shared by the workbook loader and the review sheet. Needs the ``excel`` extra."""

from __future__ import annotations

from typing import Any


def cell_text(value: Any) -> str:
    """A cell as stripped text. An integral float (Excel stores 12 as 12.0) becomes ``"12"``."""

    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def header_key(value: Any) -> str:
    """A header cell as a lower-case key with single spaces."""

    return " ".join(cell_text(value).lower().split())
