"""LaTeX edition of the report, with a NUST cover page: report/latex/report.tex and report/latex/report.pdf.

The text, tables and numbers come from report/report.html, which report/build.py writes from the result files, so the two
editions say the same thing. This script only changes the layout. Run report/build.py first, then:

    python report/build_tex.py            # needs tectonic (brew install tectonic) and rsvg-convert (brew install librsvg)

It also writes report/latex/report_latex.zip (report.tex and figures/) for Overleaf: New Project > Upload Project, then set
Menu > Compiler to XeLaTeX. Without the macOS fonts the file falls back to TeX Gyre Termes and Amiri, which TeX Live has.

It checks that section, table and figure numbers match the ones the text refers to, and that the body stays within the
brief's six pages. Fonts: Times New Roman for the text, Noto Nastaliq Urdu for the Urdu examples (both ship with macOS).
"""
import os
import re
import subprocess
import sys
import zipfile
from html.parser import HTMLParser

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "latex")
FIGS = ["fig_q1", "fig_loss", "fig_sft", "fig_forgetting"]

COVER = {
    "course": "CS 417: Large Language Models",
    "term": "Fall 2026",
    "project": "Building a Bilingual (Urdu--English) Compact Language Model via Continual Pre-Training and Instruction Tuning",
    "title": "Adapting Qwen2.5-0.5B to Urdu",
    "subtitle": "How much English to replay, and whether pretraining first helps instruction tuning",
    "members": [("Hammad Ahmed", "464773"), ("Shehryar Ahmed", "468289"), ("Wajih Us Sama", "481814")],   # name, CMS ID
    "instructor": "Dr. Naima Iltaf",
    "date": "December 2026",
}


class Node:
    def __init__(self, tag, attrs):
        self.tag, self.attrs, self.children = tag, dict(attrs), []

    @property
    def cls(self):
        return self.attrs.get("class", "").split()


class Tree(HTMLParser):
    VOID = {"img", "br", "meta", "link", "hr", "input"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root", [])
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Node(tag, attrs))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\xa0": "~", "′": r"\prm{}"}


def esc(text):
    return "".join(SPECIAL.get(ch, ch) for ch in text)


def plain(node):
    return node if isinstance(node, str) else "".join(plain(c) for c in node.children)


def inline(node):
    if isinstance(node, str):
        text = re.sub(r'(^|(?<=[\s(\[]))"', "\u201c", re.sub(r"\s+", " ", node))
        return esc(text.replace('"', "\u201d"))
    inner = "".join(inline(c) for c in node.children)
    if node.tag in ("b", "strong"):
        return r"\textbf{" + inner + "}"
    if node.tag in ("i", "em"):
        return r"\emph{" + inner + "}"
    if node.tag == "code":
        return r"\texttt{" + esc(plain(node)).replace("/", r"/\allowbreak{}") + "}"
    if node.tag == "span" and "ur" in node.cls:
        return r"\ur{" + esc(plain(node).strip()).replace("…", r"{\normalfont\ldots}") + "}"      # Noto Nastaliq has no ellipsis
    if node.tag == "br":
        return r"\newline "
    if node.tag == "a":
        return r"\href{" + node.attrs.get("href", "") + "}{" + inner + "}"
    return inner


def inline_all(node):
    return "".join(inline(c) for c in node.children).strip()


def elements(node, tag=None):
    return [c for c in node.children if isinstance(c, Node) and (tag is None or c.tag == tag)]


class Counter:
    section = subsection = table = figure = 0


def caption(cap_node, kind, n):
    """'<b>Table 3.</b> text' -> 'text', after checking that LaTeX will number it 3 as well."""
    text = inline_all(cap_node)
    m = re.match(r"\\textbf\{(Table|Figure) (\d+)\.\}\s*(.*)$", text, re.S)
    assert m and m.group(1) == kind and int(m.group(2)) == n, f"{kind} {n} is numbered differently in the HTML: {text[:60]}"
    return m.group(3)


NUMERIC = re.compile(r"^[\s\d.,%+\-–−±×\[\]()/:*]*\d[\s\d.,%+\-–−±×\[\]()/:*]*$")


def column_spec(rows, cls):
    ncol = max(len(r) for _, r in rows)
    body = [r for head, r in rows if not head]
    if "fail" in cls:
        return ">{\\raggedright\\arraybackslash}p{0.235\\linewidth}>{\\raggedright\\arraybackslash}p{0.31\\linewidth}X", True
    if "pred" in cls:
        return ">{\\raggedright\\arraybackslash}p{0.44\\linewidth}X>{\\raggedright\\arraybackslash}p{0.15\\linewidth}", True
    spec, has_x = [], False
    for j in range(ncol):
        cells = [plain(r[j]).strip() for r in body if j < len(r)]
        longest = max((len(c) for c in cells), default=0)
        if j > 0 and cells and all(NUMERIC.match(c) or c in ("", "–", "—") for c in cells):
            spec.append("r")
        elif longest > 48 and "wide" not in cls:
            spec.append("X"); has_x = True
        else:
            spec.append("l")
    return "".join(spec), has_x


def tabular(table, cls):
    rows = []
    for part in elements(table):
        for tr in (elements(part, "tr") if part.tag in ("thead", "tbody") else [part] if part.tag == "tr" else []):
            cells = elements(tr)
            rows.append((all(c.tag == "th" for c in cells), cells))
    spec, has_x = column_spec(rows, cls)
    size = r"\scriptsize\setlength{\tabcolsep}{2.6pt}" if "wide" in cls else r"\footnotesize\setlength{\tabcolsep}{4pt}"
    env = ("tabularx", r"{\linewidth}") if has_x else ("tabular", "")
    lines = [size, r"\begin{%s}%s{@{}%s@{}}" % (env[0], env[1], spec), r"\toprule"]
    for i, (head, cells) in enumerate(rows):
        text = [inline_all(c) for c in cells]
        if head:
            text = [r"\textbf{" + t + "}" if t else "" for t in text]
        lines.append(" & ".join(text) + r" \\")
        if head and (i + 1 == len(rows) or not rows[i + 1][0]):
            lines.append(r"\midrule")
        elif not head and i + 1 < len(rows) and plain(rows[i + 1][1][0]).strip().startswith("Total"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{%s}" % env[0]]
    return "\n".join(lines)


def table_block(div, width=None):
    """A div.tab: its table and caption. The caption goes above the table."""
    tab = elements(div, "table")[0]
    Counter.table += 1
    cap = caption([c for c in elements(div, "p") if "cap" in c.cls][0], "Table", Counter.table)
    body = r"\caption{" + cap + "}\n" + tabular(tab, tab.cls)
    if width:
        return r"\begin{minipage}[t]{%s\linewidth}\centering" % width + "\n" + body + "\n" + r"\end{minipage}"
    return "\\begin{table}[!htbp]\n\\centering\n" + body + "\n\\end{table}"


def figure_block(fig):
    src = os.path.splitext(os.path.basename(elements(fig, "img")[0].attrs["src"]))[0]
    Counter.figure += 1
    cap = caption([c for c in elements(fig, "p") if "cap" in c.cls][0], "Figure", Counter.figure)
    return ("\\begin{figure}[!htbp]\n\\centering\n\\includegraphics[width=\\linewidth]{figures/%s.pdf}\n\\caption{%s}\n\\end{figure}" % (src, cap))


def references(div):
    text = " ".join(plain(p) for p in elements(div, "p")).replace("\xa0", " ")
    parts = re.split(r"\[(\d+)\]\s*", text)
    items = []
    for k in range(1, len(parts) - 1, 2):
        assert int(parts[k]) == len(items) + 1, "references are not numbered 1, 2, 3, ..."
        items.append(r"\item " + esc(re.sub(r"\s+", " ", parts[k + 1]).strip()))
    return ("\\section*{References}\n\\begin{enumerate}[label={[\\arabic*]},leftmargin=2.2em,itemsep=0pt,parsep=0pt]\n\\small\n"
            + "\n".join(items) + "\n\\end{enumerate}")


def blocks(nodes, out):
    for n in nodes:
        if isinstance(n, str):
            if n.strip():
                out.append(esc(n.strip()))
            continue
        if n.tag == "h1" or (n.tag == "p" and "by" in n.cls):
            continue                                        # title and authors are on the cover
        if n.tag == "div" and "abs" in n.cls:
            text = " ".join(inline_all(p) for p in elements(n, "p"))
            text = re.sub(r"^\\textbf\{Summary\.\}\s*", "", text)
            out.append("\\begin{abstract}\n\\noindent " + text + "\n\\end{abstract}")
        elif n.tag == "h2":
            m = re.match(r"(\d+)\.\s+(.*)", plain(n).strip(), re.S)
            Counter.section += 1; Counter.subsection = 0
            assert m and int(m.group(1)) == Counter.section, f"section numbering differs at {plain(n)!r}"
            out.append(r"\section{" + esc(m.group(2)) + "}")
        elif n.tag == "h3":
            m = re.match(r"(\d+)\.(\d+)\s+(.*)", plain(n).strip(), re.S)
            Counter.subsection += 1
            assert m and (int(m.group(1)), int(m.group(2))) == (Counter.section, Counter.subsection), f"subsection numbering differs at {plain(n)!r}"
            out.append(r"\subsection{" + esc(m.group(3)) + "}")
        elif n.tag == "p":
            out.append(inline_all(n))
        elif n.tag == "ul":
            out.append("\\begin{itemize}\n" + "\n".join(r"\item " + inline_all(li) for li in elements(n, "li")) + "\n\\end{itemize}")
        elif n.tag == "figure":
            out.append(figure_block(n))
        elif n.tag == "div" and "two" in n.cls:
            left, right = elements(n, "div")
            out.append("\\begin{table}[!htbp]\n\\centering\n" + table_block(left, "0.44") + "\\hfill\n" + table_block(right, "0.53") + "\n\\end{table}")
        elif n.tag == "div" and "tab" in n.cls:
            out.append(table_block(n))
        elif n.tag == "div" and "refs" in n.cls:
            out.append(references(n))
        elif n.tag == "div" and "pend" in n.cls:
            raise SystemExit("report.html still has a PENDING block; finish it before making the LaTeX edition")
        else:
            blocks(n.children, out)


PREAMBLE = r"""\RequirePackage{fix-cm}
\documentclass[10pt,a4paper]{article}
%% Made by report/build_tex.py from report/report.html. You can edit this file directly and compile it with XeLaTeX
%% (tectonic report.tex, or Overleaf with the XeLaTeX compiler); running build_tex.py again overwrites it.
\usepackage{fontspec}
\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}
  {\setmainfont{texgyretermes}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]}
\IfFontExistsTF{Menlo}{\setmonofont{Menlo}[Scale=0.8]}{}
\IfFileExists{/System/Library/Fonts/NotoNastaliq.ttc}
  {\newfontfamily\urdufont{NotoNastaliq.ttc}[Path=/System/Library/Fonts/,Script=Arabic,Scale=0.86]}
  {\IfFontExistsTF{Noto Nastaliq Urdu}{\newfontfamily\urdufont{Noto Nastaliq Urdu}[Script=Arabic,Scale=0.86]}
    {\newfontfamily\urdufont{Amiri-Regular.ttf}[Script=Arabic]}}
\TeXXeTstate=1
\newcommand{\ur}[1]{{\urdufont\beginR #1\endR}}
\newcommand{\prm}{\iffontchar\font"2032 \char"2032\else\ensuremath{'}\fi}   % prime: from the text font if it has one
\usepackage[a4paper,top=19mm,bottom=17mm,left=18mm,right=18mm,headheight=13pt,headsep=4.5mm,footskip=7mm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx,booktabs,tabularx,array,enumitem,fancyhdr,titlesec}
\usepackage[table]{xcolor}
\usepackage[protrusion=true,expansion=false]{microtype}
\usepackage[font=small,labelfont=bf,labelsep=period]{caption}
\captionsetup[table]{position=top,skip=3pt}
\captionsetup[figure]{skip=3pt}
\definecolor{nust}{HTML}{0F4C8A}
\usepackage[hidelinks,pdftitle={Adapting Qwen2.5-0.5B to Urdu},pdfauthor={Hammad Ahmed, Shehryar Ahmed, Wajih Us Sama},pdfsubject={CS 417 Large Language Models, semester project}]{hyperref}
\setlength{\parindent}{0pt}\setlength{\parskip}{3.2pt plus 1pt}
\emergencystretch=2em
\renewcommand{\arraystretch}{1.1}
\renewcommand{\topfraction}{0.9}\renewcommand{\bottomfraction}{0.6}\renewcommand{\textfraction}{0.08}\renewcommand{\floatpagefraction}{0.8}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}\setlength{\floatsep}{7pt plus 2pt}\setlength{\intextsep}{7pt plus 2pt}
\titleformat{\section}{\normalfont\fontsize{12}{14}\selectfont\bfseries\color{nust}}{\thesection}{0.55em}{}
\titleformat{\subsection}{\normalfont\fontsize{10.5}{12.5}\selectfont\bfseries}{\thesubsection}{0.55em}{}
\titlespacing*{\section}{0pt}{8pt plus 2pt}{2.5pt}
\titlespacing*{\subsection}{0pt}{6pt plus 2pt}{1.5pt}
\setlist{itemsep=1pt,topsep=2pt,parsep=0pt,leftmargin=1.3em}
\renewenvironment{abstract}{\par\begin{center}\bfseries\fontsize{11}{13}\selectfont Abstract\end{center}\vspace{-6pt}\begin{quote}\small}{\end{quote}\vspace{-2pt}}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\footnotesize\color{black!60}CS 417: Large Language Models}
\fancyhead[R]{\footnotesize\color{black!60}Adapting Qwen2.5-0.5B to Urdu}
\fancyfoot[C]{\footnotesize\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\footnotesize\thepage}\renewcommand{\headrulewidth}{0pt}}
"""


def cover(c):
    members = "\n".join(f"{name} & {reg} \\\\" for name, reg in c["members"])
    return r"""\pagenumbering{roman}
\begin{titlepage}
\pdfbookmark[0]{Title page}{cover}
\centering
\includegraphics[width=34mm]{figures/nust-logo.png}\par
\vspace{6mm}
{\fontsize{17}{21}\selectfont\bfseries NATIONAL UNIVERSITY OF SCIENCES AND TECHNOLOGY\par}
\vspace{3mm}
{\fontsize{13.5}{17}\selectfont School of Electrical Engineering and Computer Science (SEECS)\par}
\vspace{1.5mm}
{\fontsize{12.5}{16}\selectfont Department of Computing\par}
\vspace{10mm}
{\fontsize{14}{18}\selectfont\bfseries %(course)s\par}
\vspace{1.5mm}
{\fontsize{12}{15}\selectfont %(term)s\par}
\vspace{10mm}
{\color{nust}\rule{0.82\textwidth}{1.1pt}}\par
\vspace{6mm}
{\fontsize{26}{31}\selectfont\bfseries\color{nust} %(title)s\par}
\vspace{4mm}
{\fontsize{14.5}{19}\selectfont\itshape %(subtitle)s\par}
\vspace{6mm}
{\color{nust}\rule{0.82\textwidth}{1.1pt}}\par
\vspace{7mm}
{\fontsize{13}{16}\selectfont\bfseries Semester Group Project --- Technical Report\par}
\vspace{2mm}
\begin{minipage}{0.78\textwidth}\centering\fontsize{11.5}{14.5}\selectfont %(project)s\end{minipage}\par
\vfill
{\fontsize{12}{15}\selectfont\bfseries Submitted by\par}
\vspace{3mm}
{\fontsize{11.5}{15}\selectfont
\begin{tabular}{@{}l@{\hspace{16mm}}l@{}}
\toprule
\textbf{Name} & \textbf{CMS ID} \\
\midrule
%(members)s
\bottomrule
\end{tabular}\par}
\vspace{8mm}
{\fontsize{12}{15}\selectfont\bfseries Submitted to\par}
\vspace{2mm}
{\fontsize{12}{15}\selectfont %(instructor)s\par}
\vspace{7mm}
{\fontsize{11.5}{14}\selectfont %(date)s\par}
\end{titlepage}
\pagenumbering{arabic}
""" % {**c, "members": members}


def main():
    html = open(os.path.join(HERE, "report.html"), encoding="utf-8").read()
    tree = Tree()
    tree.feed(html[html.find("<body"):])
    body = []
    blocks(tree.root.children, body)
    assert Counter.table == 12 and Counter.figure == 4, (Counter.table, Counter.figure)
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    for f in FIGS:                                      # vector figures: SVG -> PDF
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", os.path.join(OUT, "figures", f + ".pdf"), os.path.join(HERE, f + ".svg")], check=True)
    assert os.path.exists(os.path.join(OUT, "figures", "nust-logo.png")), "put the NUST logo at report/latex/figures/nust-logo.png"
    tex = PREAMBLE + "\\begin{document}\n" + cover(COVER) + "\n\n".join(body) + "\n\\end{document}\n"
    with open(os.path.join(OUT, "report.tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    run = subprocess.run(["tectonic", "-X", "compile", "--keep-logs", "report.tex"], cwd=OUT, capture_output=True, text=True)
    if run.returncode:
        sys.exit(run.stdout[-3000:] + run.stderr[-3000:])
    log = open(os.path.join(OUT, "report.log"), encoding="utf-8", errors="replace").read()
    missing = sorted(set(re.findall(r"Missing character: There is no (.) ", log)))
    overfull = re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)[^\n]*lines? (\d+)", log)
    pages = int(re.search(r"Output written on report\.xdv \((\d+) pages", log).group(1))
    assert "titlepage" in tex
    print(f"report/latex/report.pdf: {pages} pages (cover + {pages - 1}), missing glyphs: {missing or 'none'}, "
          f"overfull lines: {[(float(w), int(l)) for w, l in overfull if float(w) > 1] or 'none'}")
    with zipfile.ZipFile(os.path.join(OUT, "report_latex.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(OUT, "report.tex"), "report.tex")
        for f in [g + ".pdf" for g in FIGS] + ["nust-logo.png"]:
            z.write(os.path.join(OUT, "figures", f), "figures/" + f)
    if pages - 1 > 6:
        print("WARNING: the body is longer than the brief's six pages")


if __name__ == "__main__":
    main()
