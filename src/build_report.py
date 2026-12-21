"""
Build a self-contained, print-ready HTML version of the French report.

Why HTML and not PDF: this machine has no working PDF toolchain (pandoc /
wkhtmltopdf absent; weasyprint cannot load its native GTK/Pango libraries on
Windows). The brief asks for a PDF "if the environment supports it" - it does
not. This HTML embeds every figure as base64 so the file is fully portable, and
includes print CSS so you can open it in any browser and choose
"Print -> Save as PDF" to obtain a PDF in one step.

Run:
    python src/build_report.py
"""

from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

import markdown  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
REPORT_MD = ROOT / "reports" / "rapport_final.md"
REPORT_HTML = ROOT / "reports" / "rapport_final.html"


def embed_images(md_text: str, base_dir: Path) -> str:
    """Replace ![alt](path) image refs with base64 data URIs so HTML is portable."""
    pattern = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

    def repl(m: re.Match) -> str:
        alt, rel = m.group(1), m.group(2)
        img_path = (base_dir / rel).resolve()
        if not img_path.exists():
            return f"*[image manquante : {rel}]*"
        data = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f'![{alt}](data:image/png;base64,{data})'

    return pattern.sub(repl, md_text)


CSS = """
<style>
  @page { size: A4; margin: 2cm; }
  body { font-family: "Segoe UI", Arial, sans-serif; line-height: 1.55;
         max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a; }
  h1 { color: #1d3557; border-bottom: 3px solid #457b9d; padding-bottom: .3rem; }
  h2 { color: #1d3557; border-bottom: 1px solid #a8dadc; margin-top: 2rem;
       padding-bottom: .2rem; }
  h3 { color: #457b9d; }
  table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
  th, td { border: 1px solid #cbd5e0; padding: .45rem .6rem; text-align: left; }
  th { background: #edf2f7; }
  img { max-width: 100%; height: auto; display: block; margin: 1rem auto;
        border: 1px solid #e2e8f0; border-radius: 4px; }
  code { background: #f1f5f9; padding: .1rem .3rem; border-radius: 3px; }
  pre { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px;
        padding: 1rem; overflow-x: auto; }
  blockquote { border-left: 4px solid #457b9d; margin: 1rem 0; padding: .3rem 1rem;
               background: #f8fafc; color: #334155; }
  /* Arabic snippets render RTL correctly */
  :lang(ar) { direction: rtl; }
</style>
"""


def main() -> None:
    if not REPORT_MD.exists():
        print(f"[error] {REPORT_MD} not found")
        sys.exit(1)
    md_text = REPORT_MD.read_text(encoding="utf-8")
    md_text = embed_images(md_text, REPORT_MD.parent)

    body = markdown.markdown(
        md_text, extensions=["tables", "fenced_code", "toc"]
    )
    html = (
        '<!DOCTYPE html>\n<html lang="fr">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<title>Rapport - Analyse de Sentiments en Darija Marocaine</title>\n'
        f"{CSS}\n</head>\n<body>\n{body}\n</body>\n</html>\n"
    )
    REPORT_HTML.write_text(html, encoding="utf-8")
    size_kb = REPORT_HTML.stat().st_size / 1024
    print(f"[ok] Wrote {REPORT_HTML} ({size_kb:,.0f} KB, images embedded)")
    print("     Open it in a browser and use 'Print -> Save as PDF' for a PDF.")


if __name__ == "__main__":
    main()
