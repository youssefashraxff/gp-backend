"""Turn a phase's saved result into a PDF, so each phase's results can be downloaded.

Generic over the result: it walks the fields in order and draws each one by its shape
(text → paragraph, list of texts → numbered list, list of objects → table), so every phase
gets a PDF without its own layout code.
"""

import re
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from xml.sax.saxutils import escape

from arabic_reshaper import reshape
from bidi import get_display
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

# DejaVu Sans has Latin and Arabic glyphs in one file; bundled so every machine renders Arabic.
pdfmetrics.registerFont(TTFont("DejaVu", Path(__file__).with_name("fonts") / "DejaVuSans.ttf"))
BODY = ParagraphStyle("body", fontName="DejaVu", fontSize=9, leading=12)
HEADER = ParagraphStyle("header", parent=BODY, textColor=colors.HexColor("#555555"))
TITLE = ParagraphStyle("title", fontName="DejaVu", fontSize=18, leading=22, spaceAfter=6)
SECTION = ParagraphStyle(
    "section", fontName="DejaVu", fontSize=13, leading=16, spaceBefore=14, spaceAfter=6
)
ARABIC = re.compile(r"[\u0600-\u06ff]")
PAGE_WIDTH = A4[0] - 4 * cm  # minus the 2 cm margins


def _plain(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(map(str, value))  # one per line: choices can contain commas
    return "" if value is None else str(value)


def _text(value: Any, width: float = PAGE_WIDTH) -> str:
    """A field value as safe Paragraph markup, with any Arabic shaped and in visual order."""
    text = _plain(value)
    if text.startswith("http"):  # a link showing only its site: full URLs can fill half a page
        href = escape(text, {'"': "&quot;"})
        return f'<a href="{href}" color="#1a5fb4">{escape(_site(text))}</a>'
    if not ARABIC.search(text):
        return escape(text).replace("\n", "<br/>")
    # PDFs draw glyphs left to right as given: join the letters (reshape), wrap, then put each
    # line in visual order. Reordering before wrapping would stack RTL lines bottom-up.
    first_letter = next((c for c in text if c.isalpha()), "")
    base_dir = "R" if ARABIC.match(first_letter) else "L"
    lines = simpleSplit(reshape(text), "DejaVu", BODY.fontSize, width)
    return "<br/>".join(escape(str(get_display(line, base_dir=base_dir))) for line in lines)


def _site(text: str) -> str:
    return urlsplit(text).netloc if text.startswith("http") else text


def _label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def _table(rows: list[dict[str, Any]]) -> Table:
    if "id" not in rows[0]:  # numbered, so text like a summary's "[1, 2]" can point at rows
        rows = [{"#": number, **row} for number, row in enumerate(rows, 1)]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    columns = [[_label(key), *(_plain(row.get(key)) for row in rows)] for key in keys]
    # Each column fits its longest word (+ cell padding); the rest of the page goes to the
    # columns with longer text, so a claim gets more room than a source id.
    padding = 12
    least = [
        min(
            max(
                stringWidth(w, "DejaVu", BODY.fontSize)
                for c in col
                for w in _site(c).split() or [""]
            ),
            110,
        )
        + padding
        for col in columns
    ]
    chars = [sum(len(_site(c)) for c in col) for col in columns]
    spare = max(PAGE_WIDTH - sum(least), 0)
    widths = [w + spare * c / max(sum(chars), 1) for w, c in zip(least, chars, strict=True)]
    cells = [
        [
            Paragraph(_text(col[i], width - padding), HEADER if i == 0 else BODY)
            for col, width in zip(columns, widths, strict=True)
        ]
        for i in range(len(rows) + 1)
    ]
    table = Table(cells, colWidths=widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cccccc")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f2f2")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return table


def phase_pdf(title: str, fields: dict[str, Any]) -> bytes:
    """Render a phase result's fields ({field name: value}) as PDF bytes."""
    story: list[Any] = [Paragraph(_text(title), TITLE)]
    # The summary first, then the fields in their saved order.
    for name, value in sorted(fields.items(), key=lambda field: field[0] != "summary"):
        story.append(Paragraph(escape(_label(name)), SECTION))
        if isinstance(value, dict):
            value = [value]
        if not value:
            story.append(Paragraph("None.", BODY))
        elif isinstance(value, list) and all(isinstance(item, dict) for item in value):
            story.append(_table(value))
        elif isinstance(value, list):
            story += [Paragraph(f"{i}. {_text(item)}", BODY) for i, item in enumerate(value, 1)]
        else:
            story.append(Paragraph(_text(value), BODY))

    buffer = BytesIO()
    margin = 2 * cm
    SimpleDocTemplate(
        buffer, pagesize=A4, title=title, leftMargin=margin, rightMargin=margin
    ).build(story)
    return buffer.getvalue()
