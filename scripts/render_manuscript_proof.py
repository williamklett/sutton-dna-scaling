"""Render a print-ready, journal/preprint-grade PDF proof of PAPER_DRAFT_v1.md via Chrome headless."""

import re
import shutil
import subprocess
from pathlib import Path
import markdown

ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")
DOCS_DIR = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/docs")
DOCS_DIR.mkdir(parents=True, exist_ok=True)

MD_PATH = ART_DIR / "PAPER_DRAFT_v1.md"
HTML_PATH = ART_DIR / "scratch/SUTTON_Manuscript_Proof_v2.html"
PDF_ART = ART_DIR / "SUTTON_Manuscript_Proof_v2.pdf"
PDF_DOCS = DOCS_DIR / "SUTTON_Manuscript_Proof_v2.pdf"


def latex_to_html_math(expr: str) -> str:
    """Deterministic, zero-network LaTeX-to-HTML math formatter for all expressions in PAPER_DRAFT_v1."""
    s = expr.strip()
    # Clean spacing, arrows, & escaped underscores first (BEFORE \right so \rightarrow is never split!)
    s = s.replace(r"\_", "&#95;")
    s = s.replace(r"\rightarrow", "&rarr;").replace(r"\to", "&rarr;")
    s = s.replace(r"\,", "&#8239;").replace(r"\;", "&#8201;").replace(r"\qquad", "&emsp;&emsp;").replace(r"\quad", "&emsp;")
    s = s.replace(r"\!", "").replace(r"\left", "").replace(r"\right", "").replace(r"\big", "")

    # Expand \text, \operatorname, \mathbf, \overline, \bar, \hat, norms BEFORE ^/_ and \frac so nested braces flatten cleanly!
    s = re.sub(r"\\text\{([^{}]+)\}", r'<span class="rm">\1</span>', s)
    s = re.sub(r"\\operatorname\{([^{}]+)\}", r'<span class="op">\1</span>', s)
    s = re.sub(r"\\mathbf\{([^{}]+)\}", r"<b>\1</b>", s)
    s = re.sub(r"\\boldsymbol\{([^{}]+)\}", r"<b>\1</b>", s)
    s = re.sub(r"\\overline\{([^{}]+)\}", r'<span class="ovl">\1</span>', s)
    s = re.sub(r"\\bar\{([^{}]+)\}", r'<span class="ovl">\1</span>', s)
    s = re.sub(r"\\hat\{([^{}]+)\}", r"\1&#770;", s)
    s = re.sub(r"\\mathbb\{I\}", '<b class="rm">1</b>', s)
    s = re.sub(r"\\mathbb\{1\}", '<b class="rm">1</b>', s)
    s = re.sub(r"\\mathbb\{R\}", '<b class="rm">R</b>', s)
    s = re.sub(r"\\mathcal\{([A-Za-z]+)\}", r'<i>\1</i>', s)
    for k, v in [(r"\lVert", "&#8214;"), (r"\rVert", "&#8214;"), (r"\lvert", "&#124;"), (r"\rvert", "&#124;"), (r"\|", "&#8214;")]:
        s = s.replace(k, v)

    # Superscripts & subscripts (looped for nested subscripts like _{j \in \mathcal{F}_{\text{reg}}})
    for _ in range(3):
        s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
        s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9\+\-])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)

    # Now all \frac{...}{...} have zero nested braces!
    for _ in range(3):
        s = re.sub(
            r"\\frac\{([^{}]+)\}\{([^{}]+)\}",
            r'<span class="frac"><span class="num">\1</span><span class="den">\2</span></span>',
            s,
        )

    # Symbols
    repl = [
        (r"\arg\max", '<span class="op">argmax</span>'),
        (r"\max", '<span class="op">max</span>'),
        (r"\exp", '<span class="op">exp</span>'),
        (r"\log", '<span class="op">log</span>'),
        (r"\ln", '<span class="op">ln</span>'),
        (r"\sum", "&sum;"),
        (r"\approx", "&approx;"),
        (r"\propto", "&prop;"),
        (r"\times", "&times;"),
        (r"\cdot", "&middot;"),
        (r"\pm", "&plusmn;"),
        (r"\le", "&le;"),
        (r"\leq", "&le;"),
        (r"\ge", "&ge;"),
        (r"\geq", "&ge;"),
        (r"\ll", "&Lt;"),
        (r"\perp", "&perp;"),
        (r"\in", "&isin;"),
        (r"\Delta", "&Delta;"),
        (r"\alpha", "&alpha;"),
        (r"\tau", "&tau;"),
        (r"\pi", "&pi;"),
        (r"\beta", "&beta;"),
        (r"\mu", "&mu;"),
        (r"\sigma", "&sigma;"),
        (r"\rho", "&rho;"),
        (r"\rightarrow", "&rarr;"),
        (r"\to", "&rarr;"),
        (r"\sim", "~"),
        (r"\dots", "&hellip;"),
        (r"\ldots", "&hellip;"),
        (r"\text{–}", "&ndash;"),
        (r"\|", "&#8214;"),
        (r"\lVert", "&#8214;"),
        (r"\rVert", "&#8214;"),
        (r"\lvert", "&#124;"),
        (r"\rvert", "&#124;"),
        (r"|", "&#124;"),
        (r"\{", "{"),
        (r"\}", "}"),
    ]
    for k, v in repl:
        s = s.replace(k, v)

    # Remove any stray braces
    s = s.replace("{", "").replace("}", "")
    return s


def preprocess_markdown(md_text: str) -> tuple:
    lines = md_text.splitlines()
    title = lines[0].lstrip("# ").strip()
    # Strip title & subtitle header block (we render a bespoke editorial title block)
    body_start = 0
    for idx, ln in enumerate(lines):
        if ln.strip() == "## Abstract":
            body_start = idx
            break
    body = "\n".join(lines[body_start:])

    # Ensure blank line before top-level list items after ':' (never break indented nested sub-bullets!)
    body = re.sub(r"(:\s*)\n((?:- |\* |\d+\. ))", r"\1\n\n\2", body)

    # Protect code spans (`...`) before math parsing
    code_spans = []
    def _save_code(m):
        code_spans.append(m.group(0))
        return f"@@CODE{len(code_spans)-1}@@"
    body = re.sub(r"`[^`\n]+`", _save_code, body)

    # Also upgrade standalone inline 10^{25} outside $...$ (e.g. inside bold backticks later)
    # Handle display math $$...$$
    def _disp(m):
        return f'\n<div class="math-display">{latex_to_html_math(m.group(1))}</div>\n'
    body = re.sub(r"\$\$(.*?)\$\$", _disp, body, flags=re.S)

    # Handle inline math $...$
    def _inl(m):
        return f'<span class="math">{latex_to_html_math(m.group(1))}</span>'
    body = re.sub(r"(?<!\\)\$([^$\n]+?)\$", _inl, body)

    # Restore code spans — and render nicely (convert plain code-backtick numbers/formulas cleanly!)
    for i, cs in enumerate(code_spans):
        inner = cs[1:-1]
        # Clean superscripts like 10^{25} inside backticks -> proper HTML!
        inner_clean = re.sub(r"10\^\{([0-9\.\-]+)\}", r"10<sup>\1</sup>", inner)
        if inner_clean != inner:
            body = body.replace(f"@@CODE{i}@@", f'<span class="num-code">{inner_clean}</span>')
        else:
            body = body.replace(f"@@CODE{i}@@", cs)

    # Wrap figure + immediately following caption paragraph into a non-splitting <figure> block
    fig_pat = re.compile(
        r"!\[([^\]]*)\]\((/[^)]+\.png)\)\n\*\*(Figure \d+\..*?)\*\*(.*)",
        flags=re.M,
    )
    def _fig(m):
        alt, path, fig_hdr, rest = m.group(1), m.group(2), m.group(3), m.group(4)
        uri = Path(path).as_uri()
        cap_html = markdown.markdown(f"**{fig_hdr}**{rest}")
        cap_html = re.sub(r"^<p>|</p>$", "", cap_html.strip())
        return (
            f'\n<figure class="fig-block">\n'
            f'  <img src="{uri}" alt="{alt}" />\n'
            f'  <figcaption>{cap_html}</figcaption>\n'
            f'</figure>\n'
        )
    body = fig_pat.sub(_fig, body)
    return title, body


CSS = """
@page {
  size: letter;
  margin: 0.72in 0.68in 0.76in 0.68in;
  @top-left {
    content: "SPARSE AUTOENCODERS REVEAL HIDDEN REGULATORY SCALING IN GENOMIC LANGUAGE MODELS";
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.2pt;
    letter-spacing: 0.04em;
    color: #6b7280;
  }
  @top-right {
    content: "PREPRINT PROOF · DEC 2026";
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.2pt;
    letter-spacing: 0.04em;
    color: #6b7280;
  }
  @bottom-center {
    content: "Page " counter(page) " of " counter(pages);
    font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    color: #4b5563;
  }
}
@page :first {
  @top-left { content: none; }
  @top-right { content: none; }
}
* { box-sizing: border-box; }
body {
  font-family: "Georgia", "Charter", "Times New Roman", serif;
  font-size: 10pt;
  line-height: 1.50;
  color: #1a1a1a;
  margin: 0;
  padding: 0;
}
.title-block {
  border-bottom: 2px solid #0F4C81;
  padding-bottom: 12pt;
  margin-bottom: 14pt;
}
.kicker {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 8pt;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: #0F4C81;
  margin-bottom: 5pt;
}
h1.paper-title {
  font-family: "Georgia", serif;
  font-size: 19pt;
  line-height: 1.22;
  font-weight: 700;
  color: #111827;
  margin: 0 0 8pt 0;
}
.authors {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 9.8pt;
  font-weight: 600;
  color: #1f2937;
  margin: 0 0 2pt 0;
}
.affil {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 8.5pt;
  color: #4b5563;
  margin: 0 0 5pt 0;
}
.meta-links {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 8.2pt;
  color: #374151;
}
.meta-links a { color: #0F4C81; text-decoration: none; }
.abstract-box {
  background: #f6f8fb;
  border-left: 3.5px solid #0F4C81;
  padding: 10pt 13pt;
  margin: 0 0 14pt 0;
  border-radius: 2px;
}
.abstract-box h2 {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 8.8pt;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: #0F4C81;
  margin: 0 0 5pt 0;
  border: none;
  padding: 0;
}
.abstract-box p { margin: 0; font-size: 9.6pt; line-height: 1.48; }
h2 {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 12.2pt;
  font-weight: 700;
  color: #0F4C81;
  border-bottom: 1px solid #d1d5db;
  padding-bottom: 3pt;
  margin: 18pt 0 8pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 10.4pt;
  font-weight: 700;
  color: #1f2937;
  margin: 13pt 0 5pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
h4 {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 9.6pt;
  font-weight: 700;
  color: #374151;
  margin: 10pt 0 4pt 0;
  break-after: avoid;
}
p { margin: 0 0 7.5pt 0; text-align: left; }
ul, ol { margin: 4pt 0 8pt 0; padding-left: 17pt; }
li { margin-bottom: 4pt; }
hr { border: none; border-top: 1px solid #e5e7eb; margin: 12pt 0; }
code {
  font-family: "Georgia", "Charter", "Times New Roman", serif;
  font-size: 9.7pt;
  background: transparent;
  padding: 0;
  color: #111827;
}
.num-code {
  font-family: "Georgia", "Charter", "Times New Roman", serif;
  font-size: 9.7pt;
  background: transparent;
  padding: 0;
}
.math {
  font-family: "Georgia", "Times New Roman", serif;
  font-style: italic;
  white-space: nowrap;
}
.math .rm, .math .op, .math sup, .math sub, .math b { font-style: normal; }
.math-display {
  text-align: center;
  margin: 9pt 0;
  padding: 6pt 10pt;
  font-family: "Georgia", "Times New Roman", serif;
  font-size: 10.2pt;
  font-style: italic;
  background: #fafbfc;
  border-radius: 3px;
  break-inside: avoid;
}
.math-display .rm, .math-display .op, .math-display sup, .math-display sub, .math-display b { font-style: normal; }
.frac {
  display: inline-flex;
  flex-direction: column;
  vertical-align: middle;
  text-align: center;
  margin: 0 2pt;
  font-size: 88%;
}
.frac .num { border-bottom: 0.8pt solid #1a1a1a; padding: 0 3pt 1pt 3pt; }
.frac .den { padding: 1pt 3pt 0 3pt; }
.ovl { text-decoration: overline; }

/* Tables: crisp scientific journal formatting, zero right-margin overflow! */
table {
  width: 100%;
  border-collapse: collapse;
  margin: 9pt 0 11pt 0;
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 7.2pt;
  line-height: 1.28;
  table-layout: auto;
}
thead { display: table-header-group; }
tr { break-inside: avoid; page-break-inside: avoid; }
th {
  background: #0F4C81;
  color: #ffffff;
  font-weight: 600;
  text-align: left;
  padding: 4.5pt 4pt;
  border-bottom: 1.5pt solid #09355c;
  vertical-align: bottom;
}
td {
  padding: 3.6pt 4pt;
  border-bottom: 0.5pt solid #d1d5db;
  vertical-align: top;
  overflow-wrap: break-word;
}
tbody tr:nth-child(even) { background: #f9fafb; }
td code, th code {
  font-size: 6.9pt;
  background: transparent;
  padding: 0;
  color: inherit;
}

/* Figures: guaranteed together with caption, crisp borderless print look */
figure.fig-block {
  margin: 11pt 0 13pt 0;
  padding: 6pt 0 2pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
  text-align: center;
}
figure.fig-block img {
  max-width: 100%;
  max-height: 6.2in;
  width: auto;
  height: auto;
  object-fit: contain;
  display: block;
  margin: 0 auto 6pt auto;
}
figure.fig-block figcaption {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  font-size: 8.1pt;
  line-height: 1.38;
  color: #374151;
  text-align: left;
  padding: 0 2pt;
}
.refs ol { padding-left: 18pt; font-size: 7.5pt; line-height: 1.25; }
.refs li { margin-bottom: 1.1pt; }
.ext-data-start { page-break-before: always; break-before: page; }
.ext-data-start table { font-size: 6.45pt; line-height: 1.19; }
.ext-data-start th, .ext-data-start td { padding: 2.25pt 2.9pt; }
.ext-data-start p { font-size: 8.2pt; line-height: 1.34; color: #374151; margin: 3pt 0 5pt 0; }
.ext-data-start p code { font-size: 8.0pt; }
"""


def main():
    raw_md = MD_PATH.read_text()
    title, body_md = preprocess_markdown(raw_md)
    body_html = markdown.markdown(body_md, extensions=["tables", "fenced_code"])

    # Wrap Abstract section nicely inside .abstract-box
    body_html = re.sub(
        r"<h2>Abstract</h2>\s*(.*?)<hr\s*/?>",
        r'<div class="abstract-box"><h2>Abstract</h2>\1</div>',
        body_html,
        count=1,
        flags=re.S,
    )
    # Wrap References list nicely (supports both numbered <ol> and <ul>)
    body_html = re.sub(
        r"(<h2>References</h2>\s*<[ou]l>.*?</[ou]l>)",
        r'<div class="refs">\1</div>',
        body_html,
        count=1,
        flags=re.S,
    )
    # Clean page break before Extended Data section
    body_html = re.sub(
        r"(<h2>Extended Data Tables</h2>.*)",
        r'<div class="ext-data-start">\1</div>',
        body_html,
        count=1,
        flags=re.S,
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>{CSS}</style>
</head>
<body>
  <div class="title-block">
    <div class="kicker">Working Preprint Proof · Manuscript Draft v10 (NMI Format)</div>
    <h1 class="paper-title">{title}</h1>
    <div class="authors">William Klett</div>
    <div class="affil">Department of Electrical and Computer Engineering · Quantitative and Computational Biology (QCB 455) · Princeton University</div>
    <div class="meta-links">
      December 4, 2026 &nbsp;·&nbsp; Code, frozen weights, &amp; full tables:
      <a href="https://github.com/williamklett/sutton-dna-scaling">github.com/williamklett/sutton-dna-scaling</a>
    </div>
  </div>
  {body_html}
</body>
</html>
"""
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(html_doc)

    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_ART}",
        HTML_PATH.as_uri(),
    ]
    subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert PDF_ART.exists() and PDF_ART.stat().st_size > 100_000, "PDF failed to render!"
    shutil.copy2(PDF_ART, PDF_DOCS)
    print(f"Rendered PDF proof:\n  {PDF_ART}\n  {PDF_DOCS}")


if __name__ == "__main__":
    main()
