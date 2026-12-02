"""Render results/executive_summary.md to a self-contained, minimal HTML page next to it.

Usage:
    python src/render_summary.py                  # writes results/executive_summary.html
    python src/render_summary.py --fragment OUT   # writes only title, style and body (for a hosted page), links as text
"""
import base64
import re
import sys
from pathlib import Path

import mistune

SOURCE = Path(__file__).resolve().parents[1] / "results" / "executive_summary.md"
TITLE = "Wildlife Strike Risk Summary"

CSS = """
:root { color-scheme: light dark;
  --bg: light-dark(#ffffff, #141413); --text: light-dark(#1f1f1d, #ecebe8); --muted: light-dark(#6b6a66, #a3a29d);
  --rule: light-dark(#e3e2de, #33322f); --accent: light-dark(#2a78d6, #6aa6ec); --soft: light-dark(#f6f6f4, #1e1e1c); }
:root[data-theme=light] { color-scheme: light; }
:root[data-theme=dark] { color-scheme: dark; }
* { box-sizing: border-box; min-width: 0; }
body { margin: 0; color: var(--text); background: var(--bg); overflow-x: clip;
       font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 860px; margin: 0 auto; padding-block: 48px 64px;
       padding-left: max(5vw, 16px, env(safe-area-inset-left, 0px)); padding-right: max(5vw, 16px, env(safe-area-inset-right, 0px)); }
h1 { font-size: 28px; line-height: 1.2; margin: 0 0 14px; letter-spacing: -0.01em; }
h2 { font-size: 17px; margin: 34px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--rule); }
p { margin: 6px 0; }
h1 + p, h1 + p + p { color: var(--muted); }
strong { font-weight: 600; }
ul, ol { margin: 8px 0; padding-left: 22px; }
li { margin: 4px 0; }
li > ul { margin: 2px 0; }
.scroll { overflow-x: auto; margin: 10px 0 12px; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th { text-align: left; font-weight: 600; color: var(--muted); font-size: 13px; padding: 6px 10px;
     border-bottom: 1px solid var(--text); vertical-align: bottom; }
td { padding: 6px 10px; border-bottom: 1px solid var(--rule); vertical-align: top; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
td.num, td:nth-child(2) { white-space: nowrap; }
tr:last-child td { border-bottom: none; }
h2:first-of-type + ul { background: var(--soft); border-left: 3px solid var(--accent); padding: 12px 16px 12px 34px; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
h3 { font-size: 15px; margin: 18px 0 4px; }
img { display: block; max-width: 100%; height: auto; margin: 14px 0 4px; border-radius: 4px; }
p:has(> img) + p { color: var(--muted); font-size: 13px; }
main > p:last-child { margin-top: 28px; color: var(--muted); font-size: 13px; }
@media (max-width: 600px) {
  h1 { font-size: 24px; }
  table { font-size: 13px; }
  th, td { padding: 6px 4px; }
}
@media print {
  @page { margin: 14mm; }
  body { font-size: 10pt; background: #fff; color: #1f1f1d; }
  main { max-width: none; padding: 0; }
  h1 { font-size: 18pt; }
  h2 { font-size: 12pt; margin-top: 16px; break-after: avoid; }
  table, img { break-inside: avoid; }
  table { font-size: 9pt; }
  img { max-height: 90mm; width: auto; }
  a { color: inherit; }
}
"""


def mark_numeric(row):
    """Mark numeric cells of a table row (never the first column, which holds labels)."""
    first, rest = row.split("</td>", 1) if "</td>" in row else (row, "")
    rest = re.sub(r"<td>(?=(?:<strong>)?[\d$×\-−]|</td>)", '<td class="num">', rest)
    return first + ("</td>" + rest if rest else "")


def align_headers(table):
    """Right-align the header of every column whose body cells are all numeric."""
    rows = re.findall(r"<tr>(.*?)</tr>", table, flags=re.S)
    body_rows = [re.findall(r"<td( class=\"num\")?>", r) for r in rows[1:]]
    numeric = [all(len(r) > j and r[j] for r in body_rows) for j in range(len(body_rows[0]))]
    headers = iter(numeric)
    return re.sub(r"<th>", lambda m: '<th class="num">' if next(headers) else "<th>", table)


def embed_image(match):
    """Replace an image path (relative to the report) with a base64 data URI, so the page is self-contained."""
    data = base64.b64encode((SOURCE.parent / match.group(1)).read_bytes()).decode("ascii")
    return f'src="data:image/png;base64,{data}"'


def render_body(markdown_text):
    """Convert the Markdown report to HTML: numeric table columns right-aligned, tables in scroll wrappers, images embedded.

    Args:
        markdown_text: The report in Markdown (with pipe tables).

    Returns:
        HTML for the page body.
    """
    body = mistune.create_markdown(plugins=["table"])(markdown_text)
    body = re.sub(r'<td style="text-align:\w+">', "<td>", body)
    body = re.sub(r"<tr>.*?</tr>", lambda m: mark_numeric(m.group(0)), body, flags=re.S)
    body = re.sub(r"<table>.*?</table>", lambda m: '<div class="scroll">' + align_headers(m.group(0)) + "</div>",
                  body, flags=re.S)
    body = re.sub(r'src="([^"]+\.png)"', embed_image, body)
    return body


if __name__ == "__main__":
    body = render_body(SOURCE.read_text(encoding="utf-8"))
    if len(sys.argv) > 2 and sys.argv[1] == "--fragment":
        # Hosted page: links to repository files would not resolve, so keep their text only
        body = re.sub(r"<a [^>]*>(.*?)</a>", r"\1", body)
        out = Path(sys.argv[2])
        out.write_text(f'<title>{TITLE}</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n'
                       f"<style>{CSS}</style>\n<main>\n{body}</main>\n", encoding="utf-8")
    else:
        out = SOURCE.with_suffix(".html")
        out.write_text(f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                       f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{TITLE}</title>\n'
                       f"<style>{CSS}</style>\n</head>\n<body>\n<main>\n{body}</main>\n</body>\n</html>\n", encoding="utf-8")
    print("written", out)
