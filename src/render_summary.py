"""Render a Markdown report (default results/executive_summary.md) to a self-contained, minimal HTML page next to it.

Usage: python src/render_summary.py [path/to/report.md]
"""
import re
import sys
from pathlib import Path

import mistune

source = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "executive_summary.md")
body = mistune.create_markdown(plugins=["table"])(source.read_text(encoding="utf-8"))
# Right-align numeric table cells (numbers, $, ×, %, ranges)


def mark_numeric(row):
    """Mark numeric cells of a table row (never the first column, which holds labels)."""
    first, rest = row.split("</td>", 1) if "</td>" in row else (row, "")
    rest = re.sub(r"<td>(?=(?:<strong>)?[\d$×\-−]|</td>)", '<td class="num">', rest)
    return first + ("</td>" + rest if rest else "")


body = re.sub(r"<tr>.*?</tr>", lambda m: mark_numeric(m.group(0)), body, flags=re.S)
body = re.sub(r'<td style="text-align:\w+">', "<td>", body)


def align_headers(table):
    """Right-align the header of every column whose body cells are all numeric."""
    rows = re.findall(r"<tr>(.*?)</tr>", table, flags=re.S)
    body_rows = [re.findall(r"<td( class=\"num\")?>", r) for r in rows[1:]]
    numeric = [all(len(r) > j and r[j] for r in body_rows) for j in range(len(body_rows[0]))]
    headers = iter(numeric)
    return re.sub(r"<th>", lambda m: '<th class="num">' if next(headers) else "<th>", table)


body = re.sub(r"<table>.*?</table>", lambda m: align_headers(m.group(0)), body, flags=re.S)

CSS = """
:root { --text: #1f1f1d; --muted: #6b6a66; --rule: #e3e2de; --accent: #2a78d6; --soft: #f6f6f4; }
* { box-sizing: border-box; }
body { margin: 0; color: var(--text); background: #fff;
       font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 820px; margin: 0 auto; padding: 48px 28px 64px; }
h1 { font-size: 26px; line-height: 1.25; margin: 0 0 14px; letter-spacing: -0.01em; }
h2 { font-size: 17px; margin: 34px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--rule); }
p { margin: 6px 0; }
h1 + p, h1 + p + p { color: var(--muted); }
strong { font-weight: 600; }
ul, ol { margin: 8px 0; padding-left: 22px; }
li { margin: 4px 0; }
li > ul { margin: 2px 0; }
table { width: 100%; border-collapse: collapse; margin: 10px 0 12px; font-size: 14px; font-variant-numeric: tabular-nums; }
th { text-align: left; font-weight: 600; color: var(--muted); font-size: 12.5px; padding: 6px 10px;
     border-bottom: 1px solid var(--text); vertical-align: bottom; }
td { padding: 6px 10px; border-bottom: 1px solid var(--rule); vertical-align: top; }
td.num, th.num { text-align: right; }
td.num, td:nth-child(2) { white-space: nowrap; }
tr:last-child td { border-bottom: none; }
h2:first-of-type + ul { background: var(--soft); border-left: 3px solid var(--accent); padding: 12px 16px 12px 34px; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
em { font-style: italic; }
main > p:last-child { margin-top: 28px; color: var(--muted); font-size: 13px; }
@media print {
  @page { margin: 14mm; }
  body { font-size: 10pt; }
  main { max-width: none; padding: 0; }
  h1 { font-size: 18pt; }
  h2 { font-size: 12pt; margin-top: 16px; break-after: avoid; }
  table { font-size: 9pt; break-inside: avoid; }
  a { color: var(--text); }
}
"""
html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wildlife Strike Risk: Executive Summary</title>
<style>{CSS}</style>
</head>
<body>
<main>
{body}</main>
</body>
</html>
"""
source.with_suffix(".html").write_text(html, encoding="utf-8")
print("written", source.with_suffix(".html"))
