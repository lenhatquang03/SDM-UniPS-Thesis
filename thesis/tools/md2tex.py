"""Convert a thesis draft (thesis/drafts/*.md) into a manuscript chapter (thesis/manuscript/Chapter/*.tex).

Usage:  python md2tex.py DRAFT.md OUT.tex      (normally called by tools/build.sh)

Follows the conventions in thesis/drafts/README.md; the resulting look is fixed in
thesis/FORMAT_RULES.md (layout itself lives in manuscript/main.tex, not here):
  #  chapter title (skipped; main.tex holds it)   ## section   ### subsection
  $...$ / $$...$$ math (display math stays inside its paragraph), `code`, **bold**, *italic*
  [FIGURE: Figure/x.pdf — caption]      -> figure environment, label fig:x
  "Table: caption" + Markdown table      -> booktabs tabular, column widths from font metrics
  ``` directory listing ```             -> dirtree in the thesistree environment
  ``` other code ```                    -> fancyvrb Verbatim
  long captions                          -> first sentence in the List of Figures/Tables
  "> NOTE: ..." lines                    -> dropped (messages to the reviewer)
  [FIGURE: description]  (no file yet)   -> framed placeholder, not numbered
  "- item" / "1. item" lines             -> itemize / enumerate (one style, set in main.tex)
  "double quotes"                        -> ``double quotes'' (correct opening quote)
  <!-- comments -->                      -> dropped (used for lint-ok markers)
  [Author Year] citations                -> \\cite{key} via CITE below
  "Figure C.N" / "Table C.N"             -> \\ref to the N-th figure / table of chapter C (any
                                           draft: 3_..., appendix_a_... -> A); unknown -> warning
  [[Section title]] / [[Chapter title]]  -> Section~\\ref{...} / Chapter~\\ref{...}, from the
                                           headings of all drafts in the same folder
"""
import re
import sys

import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from citations import CITE  # noqa: E402

# heading text -> label (labels already used by the manuscript stubs where they exist)
LABELS = {
    'Datasets': 'sec:datasets',
    'SDM-UniPS': 'sec:sdm-walkthrough',
    'Implementation Details': 'sec:implementation',
    'Training Pipeline': 'sec:training-pipeline',
    'Deviations from the Released Code': 'sec:deviations',
    'Baseline Correction: the Dead Coarse Branch': 'sec:baseline-correction',
    'Hardware and Shared Settings': 'sec:hardware-settings',
    'Evaluation Protocol': 'sec:eval-protocol',
}

# chapter titles (the "# " line of each draft) -> labels set in main.tex
CHAPTER_LABELS = {
    'Introduction': 'chap:introduction',
    'Background and Literature Review': 'chap:background',
    'Baseline and Experimental Framework': 'chap:baseline',
    'B1: Wavelet Convolution Backbone': 'chap:b1',
    'B2: Wavelet-Energy Saliency Sampling': 'chap:b2',
    'C: Carrier Tokens and Deformable Attention': 'chap:c',
    'Decoupled Context/Query Decoder': 'chap:decoupled',
    'Discussion': 'chap:discussion',
    'Conclusions': 'chap:conclusions',
    'Hyperparameters': 'app:hyperparameters-chap',
    'Per-Object DiLiGenT Results': 'app:per-object',
    'Derivations for the Sampling Objective': 'app:derivations',
    'Derivations for the Dead Coarse Branch': 'app:dead-branch',
}
SPECIAL_LABELS = {'From Objects to Training Samples': 'sec:objects-to-samples'}


def heading_label(title):
    return LABELS.get(title) or SPECIAL_LABELS.get(title) or 'sec:' + slug(title)


def heading_index(folder):
    """[[Title]] targets from every draft in the folder: title -> (kind, label)."""
    idx = {}
    for f in sorted(os.listdir(folder)):
        if not f.endswith('.md') or f.isupper() or f in ('README.md', 'REVISION_RULES.md'):
            continue
        with open(os.path.join(folder, f), encoding='utf-8') as fh:
            lines = fh.read().split('\n')
        for line in lines:
            if line.startswith('# '):
                t = line[2:].strip()
                if t in CHAPTER_LABELS:
                    lab = CHAPTER_LABELS[t]
                    idx[t] = ('Appendix' if lab.startswith('app:') else 'Chapter', lab)
            elif line.startswith('## ') or line.startswith('### '):
                t = line.split(' ', 1)[1].strip()
                idx.setdefault(t, ('Section', heading_label(t)))
    return idx


INDEX = {}
FLOATS = {}       # ('Figure'|'Table', chapter id, n) -> label, from every draft in the folder
WARN = []

FIG_LINE = re.compile(r'\[FIGURE: (Figure/\S+)\s+(?:—|–|--|-)\s+(.*)\]\s*$')
PLACEHOLDER = re.compile(r'\[FIGURE: (?!Figure/)(.*)\]\s*$')
LIST_ITEM = re.compile(r'^(\s*)([-*]|\d+[.)])\s+(.*)$')


def chapter_id(filename):
    """'3_baseline_framework.md' -> '3'; 'appendix_b_per_object.md' -> 'B'; otherwise None."""
    base = os.path.basename(filename)
    m = re.match(r'^(\d+)_', base)
    if m:
        return m.group(1)
    m = re.match(r'^appendix_([a-z])_', base)
    return m.group(1).upper() if m else None


def fig_label(path):
    return 'fig:' + slug(path.split('/')[-1].rsplit('.', 1)[0].replace('fig_', '', 1))


def float_labels(lines, chapter=None):
    """Figure and table labels of one draft, in order of appearance. Table labels come from the
    caption; the chapter keeps similar captions of two chapters apart, a counter those within one."""
    figs, tabs, seen = [], [], set()
    for l in lines:
        m = FIG_LINE.match(l)
        if m:
            figs.append(fig_label(m.group(1)))
        if l.startswith('Table: '):
            base = 'tab:' + (f'{chapter.lower()}-' if chapter else '') + slug(l[7:])[:40]
            lab, k = base, 2
            while lab in seen:
                lab, k = f'{base}-{k}', k + 1
            seen.add(lab)
            tabs.append(lab)
    return figs, tabs


def float_index(folder):
    idx = {}
    for f in sorted(os.listdir(folder)):
        cid = chapter_id(f)
        if not f.endswith('.md') or cid is None:
            continue
        with open(os.path.join(folder, f), encoding='utf-8') as fh:
            figs, tabs = float_labels(fh.read().split('\n'), cid)
        idx.update({('Figure', cid, n): lab for n, lab in enumerate(figs, 1)})
        idx.update({('Table', cid, n): lab for n, lab in enumerate(tabs, 1)})
    return idx


UNICODE = {
    '×': r'$\times$', '→': r'$\rightarrow$', '·': r'$\cdot$', '²': r'$^2$', '…': r'\ldots{}',
    '—': '---', '–': '--', '⋮': r'$\vdots$', '≥': r'$\geq$', '≤': r'$\leq$',
}
TREE = {'└──': '`--', '├──': '|--', '│': '|', '└': '`', '├': '|', '─': '-'}


def slug(text):
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')


def esc(text):
    for a, b in (('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('#', r'\#'),
                 ('_', r'\_'), ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'),
                 ('^', r'\textasciicircum{}')):
        text = text.replace(a, b)
    for a, b in UNICODE.items():
        text = text.replace(a, b)
    return text


def inline(text, in_caption=False):
    """Escape running text, keeping $math$ and turning `code`, **b**, *i*, [cite] into LaTeX."""
    out = []
    for part in re.split(r'(\$[^$]+\$|`[^`]+`)', text):
        if not part:
            continue
        if part.startswith('$'):
            out.append(part)
        elif part.startswith('`'):
            code = part[1:-1]
            if in_caption:   # \path breaks long names; \protect keeps it intact in the LoF/LoT
                out.append(r'\protect\path{' + code + '}')
            else:
                out.append(r'\path{' + code + '}')
        else:
            for k, v in CITE.items():
                part = part.replace(f'[{k}]', f'@@CITE{{{v}}}@@')
            for m in re.findall(r'\[\[(.+?)\]\]', part):
                if m in INDEX:
                    kind, lab = INDEX[m]
                    part = part.replace(f'[[{m}]]', f'@@REF{{{kind}}}{{{lab}}}@@')
                else:
                    WARN.append(f'unknown cross-reference [[{m}]]')
            for m in re.findall(r'\[([A-Z][^\[\]]*?\d{4})\]', part):
                WARN.append(f'unknown citation [{m}] (add it to tools/citations.py)')
            part = esc(part)
            part = re.sub(r'@@CITE\\\{(.+?)\\\}@@', lambda m: r'~\cite{' + m.group(1).replace('\\_', '_') + '}', part)
            part = re.sub(r'@@REF\\\{(\w+)\\\}\\\{(.+?)\\\}@@',
                          lambda m: m.group(1) + r'~\ref{' + m.group(2).replace('\\_', '_') + '}', part)
            part = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', part)
            part = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'\\textit{\1}', part)
            part = part.replace(" '", " `").replace("' ", "' ")
            part = re.sub(r'"([^"]+)"', r"``\1''", part)
            out.append(part)
    text = ''.join(out)
    text = re.sub(r'\s+~\\cite', r'~\\cite', text)
    return text


NUMERIC = re.compile(r'^[+\-−±]?\d[\d,]*(\.\d+)?\s*(%|°)?$')

# ---------------------------------------------------------------- table geometry
# Column widths are computed from the real font metrics (Times AFM; Inconsolata is monospaced),
# at the table font size, so the converter knows before LaTeX runs whether a table fits.
LINEWIDTH = 425.2          # pt, 15 cm: A4 minus the 3.5 cm and 2.5 cm margins (main.tex)
TABLE_PT = 11.86           # \small at the 13 pt base size
COLSEP = 6.0               # \tabcolsep; the outer edges are removed with @{}
SAFETY = 6.0               # pt kept free, for kerning the AFM sum does not see (4.0 left Table 6.1 1.7 pt too wide)
TT_EM = 0.5 * 0.9          # Inconsolata advance width (500/1000) x zi4 scale 0.9
SPECIAL = {'×': 'multiply', '–': 'endash', '—': 'emdash', '…': 'ellipsis', '·': 'periodcentered',
           '°': 'degree', '±': 'plusminus', '→': None, '≥': None, '≤': None, '²': 'twosuperior'}


def _afm(name):
    import subprocess
    try:
        path = subprocess.run(['kpsewhich', name], capture_output=True, text=True).stdout.strip()
        by_code, by_name = {}, {}
        for line in open(path, encoding='latin-1'):
            m = re.match(r'C (-?\d+) ; WX (\d+) ; N (\S+)', line)
            if m:
                code, wx, nm = int(m.group(1)), int(m.group(2)), m.group(3)
                by_name[nm] = wx
                if 32 <= code < 127:
                    by_code[chr(code)] = wx
        return by_code, by_name
    except Exception:          # no TeX installation: fall back to an average glyph
        return {}, {}


AFM = {'r': _afm('ptmr8a.afm'), 'b': _afm('ptmb8a.afm')}


def glyphs_width(text, weight='r'):
    by_code, by_name = AFM[weight]
    w = 0
    for ch in text:
        if ch in by_code:
            w += by_code[ch]
        elif SPECIAL.get(ch) in by_name:
            w += by_name[SPECIAL[ch]]
        else:
            w += 1000 if ch in '→≥≤' else 500
    return w / 1000 * TABLE_PT


def cell_runs(cell, bold=False):
    """Split a Markdown cell into (text, kind) runs; kind is 'tt', 'r' or 'b'."""
    runs = []
    for part in re.split(r'(`[^`]+`|\$[^$]+\$)', cell):
        if not part:
            continue
        if part.startswith('`'):
            runs.append((part[1:-1], 'tt'))
        elif part.startswith('$'):
            runs.append((re.sub(r'\\[a-zA-Z]+|[{}^_\\]', '', part[1:-1]), 'm'))
        else:
            for k, seg in enumerate(re.split(r'\*\*', part)):
                if seg:
                    runs.append((seg.replace('*', ''), 'b' if (bold or k % 2) else 'r'))
    return runs


def run_width(text, kind):
    if kind == 'tt':
        return len(text) * TT_EM * TABLE_PT
    return glyphs_width(text, 'r' if kind == 'm' else kind)


def cell_width(cell, bold=False):
    return sum(run_width(t, k) for t, k in cell_runs(cell, bold))


def cell_min_width(cell, bold=False):
    """Widest piece that cannot be broken: a word (breakable after an explicit hyphen) or a
    code span (breakable anywhere by xurl, but kept whole up to 24 characters); inline math
    is one piece."""
    best = 0.0
    for text, kind in cell_runs(cell, bold):
        if kind == 'tt':
            best = max(best, min(len(text), 24) * TT_EM * TABLE_PT)
            continue
        if kind == 'm':              # inline math does not break at its spaces
            best = max(best, glyphs_width(text))
            continue
        for word in text.split():
            for piece in re.findall(r'[^-–]*[-–]?', word):
                if piece:
                    best = max(best, glyphs_width(piece, kind))
    return best


def break_lines(text, width, bold=True):
    """Greedy line breaking of a header at word boundaries, by measured width."""
    lines, cur = [], ''
    for word in text.split():
        trial = (cur + ' ' + word).strip()
        if cur and cell_width(trial, bold) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def caption_cmd(cap):
    """\\caption with a short form for the List of Figures/Tables: the first sentence, when the
    caption has more than one (FORMAT_RULES.md, Captions)."""
    m = re.search(r'(?<=[a-z0-9)\]])\.\s+(?=[A-Z(])', cap)
    if m:
        return r'\caption[{' + inline(cap[:m.start() + 1], True) + '}]{' + inline(cap, True) + '}'
    return r'\caption{' + inline(cap, True) + '}'


def table(caption, rows, label):
    """Markdown table -> booktabs tabular (FORMAT_RULES.md, Tables).

    Alignment comes from the separator row (':--' left, ':-:' centre, '--:' right); without a
    marker, numeric columns are right-aligned and the others left-aligned. Widths are decided
    here, from the font metrics, in three steps, stopping at the first that fits the text width:
    (1) every column at its natural width; (2) the same, with a header that is much longer than
    its column's cells stacked on two lines; (3) columns whose content can wrap get a paragraph
    column: first the width of their longest unbreakable word, then a share of the space left,
    in proportion to how much more they need. Headers sit on a common bottom line.
    """
    split = lambda r: [c.strip() for c in r.strip().strip('|').split('|')]
    header, marks, body = split(rows[0]), split(rows[1]), [split(r) for r in rows[2:]]
    n = len(header)
    body = [r + [''] * (n - len(r)) for r in body]
    plain = lambda c: re.sub(r'[`*$\\{}]', '', c).strip()

    def align(i):
        m = marks[i] if i < len(marks) else ''
        if m.startswith(':') and m.endswith(':'):
            return 'c'
        if m.endswith(':'):
            return 'r'
        if m.startswith(':'):
            return 'l'
        cells = [plain(r[i]) for r in body if plain(r[i]) not in ('', '—', '-')]
        return 'r' if cells and all(NUMERIC.match(c) for c in cells) else 'l'

    al = [align(i) for i in range(n)]
    content = [max([cell_width(r[i]) for r in body] or [0]) for i in range(n)]
    content_min = [max([cell_min_width(r[i]) for r in body] or [0]) for i in range(n)]
    head_w = [cell_width(h, True) for h in header]
    avail = LINEWIDTH - 2 * COLSEP * (n - 1) - SAFETY

    # (1) natural widths, headers on one line
    head_lines = [[h] for h in header]
    nat = [max(content[i], head_w[i]) for i in range(n)]
    width = [None] * n                     # None: natural-width column; else a p-column in pt
    if sum(nat) > avail:
        # (2) stack headers that are much wider than their column
        for i in range(n):
            if len(header[i].split()) > 1 and head_w[i] > content[i] + 0.5 * TABLE_PT:
                words = header[i].split()
                k = (len(words) + 1) // 2
                head_lines[i] = [' '.join(words[:k]), ' '.join(words[k:])]
                nat[i] = max(content[i], *[cell_width(x, True) for x in head_lines[i]])
    if sum(nat) > avail:
        # (3) paragraph columns for the columns that can wrap
        mins = [max(content_min[i], max(cell_min_width(x, True) for x in head_lines[i]))
                for i in range(n)]
        wrap = [i for i in range(n) if al[i] != 'r' and nat[i] - mins[i] > TABLE_PT]
        fixed = sum(nat[i] for i in range(n) if i not in wrap)
        need = sum(nat[i] - mins[i] for i in wrap)
        extra = avail - fixed - sum(mins[i] for i in wrap)
        if extra < 0 or not wrap:
            WARN.append(f'table "{caption[:40]}" is wider than the text even with wrapped '
                        f'columns ({sum(mins) + 2 * COLSEP * (n - 1):.0f} pt > {LINEWIDTH:.0f} pt): '
                        'shorten its cells or split it')
        for i in wrap:
            width[i] = mins[i] + max(extra, 0) * (nat[i] - mins[i]) / need
            head_lines[i] = break_lines(header[i], width[i])

    def colspec(i):
        if width[i] is None:
            return al[i]
        frac = width[i] / LINEWIDTH
        para = {'l': r'\raggedright', 'c': r'\centering', 'r': r'\raggedleft'}[al[i]]
        return r'>{' + para + r'\arraybackslash}p{' + f'{frac:.3f}' + r'\linewidth}'

    def head(i):
        if len(head_lines[i]) == 1:
            return r'\textbf{' + inline(head_lines[i][0]) + '}'
        return (r'\begin{tabular}[b]{@{}' + al[i] + r'@{}}'
                + r'\\'.join(r'\textbf{' + inline(x) + '}' for x in head_lines[i]) + r'\end{tabular}')

    lines = [r'\begin{table}[htbp]', r'\centering', r'\small',
             caption_cmd(caption), r'\label{' + label + '}',
             r'\begin{tabular}{@{}' + ''.join(colspec(i) for i in range(n)) + '@{}}', r'\toprule',
             ' & '.join(head(i) for i in range(n)) + r' \\', r'\midrule']
    for k, r in enumerate(body):
        if k == len(body) - 1 and k > 0 and plain(r[0]).lower().startswith('total'):
            lines.append(r'\midrule')   # a closing "**Total**" row gets its own rule
        lines.append(' & '.join(inline(c) for c in r) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    return '\n'.join(lines)


# ---------------------------------------------------------------- code blocks
BOX = '├└│'


def tex_tt(s):
    """Escape text set in typewriter inside a directory tree (no line breaking needed)."""
    for a, b in (('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('#', r'\#'),
                 ('_', r'\_'), ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'),
                 ('^', r'\textasciicircum{}'), ('$', r'\$')):
        s = s.replace(a, b)
    return s


def is_tree(block):
    rows = [b for b in block if b.strip()]
    if not rows:
        return False
    if any(ch in b for b in rows for ch in BOX):
        return True
    # an indented path listing: first line is a directory, no spaces inside the names
    return rows[0].rstrip().endswith('/') and all(
        ' ' not in re.split(r'\s{2,}#', b.strip())[0] for b in rows)


def tree(block):
    """Directory listing -> dirtree inside the thesistree environment (main.tex).

    Box-drawing listings ("├── name   # comment") get their level from the column of the
    connector (4 characters per level); plain indented listings from the indentation
    (2 spaces per level). Comments after "  #" are set in roman, aligned in one column.
    """
    boxed = any(ch in b for b in block for ch in BOX)
    nodes = []
    for b in block:
        if not b.strip() or set(b.strip()) <= set('│ '):
            continue
        k = min([b.find(c) for c in '├└' if c in b] or [-1])
        if boxed:
            level = k // 4 + 2 if k >= 0 else 1
            text = b[k:].lstrip('├└─ ') if k >= 0 else b.strip()
        else:
            level = (len(b) - len(b.lstrip(' '))) // 2 + 1
            text = b.strip()
        m = re.match(r'^(.*?)\s{2,}#\s*(.*)$', text)
        name, comment = (m.group(1).strip(), m.group(2).strip()) if m else (text.strip(), '')
        nodes.append((level, tex_tt(name), inline(comment, True) if comment else ''))
    lines = [r'\begin{thesistree}']
    lines += [rf'\DTmeasure{{{lv}}}{{{nm}}}' for lv, nm, cm in nodes if cm]
    lines.append(r'\dirtree{%')
    for lv, nm, cm in nodes:
        body = rf'\DTnode{{{lv}}}{{{nm}}}{{{cm}}}' if cm else nm
        lines.append(f'.{lv} {{{body}}}. ')
    lines += ['}', r'\end{thesistree}', '']
    return lines


def convert(md, chapter=None):
    md = re.sub(r'<!--.*?-->', '', md, flags=re.S)       # comments (e.g. lint-ok markers) never print
    lines = md.split('\n')
    out = [r'\documentclass[../main.tex]{subfiles}', r'\begin{document}',
           '% GENERATED from thesis/drafts by thesis/tools/md2tex.py -- edit the draft, not this file.',
           '% Layout and typography live in main.tex; see thesis/FORMAT_RULES.md.', '']
    fig_labels, tab_labels = float_labels(lines, chapter)
    i, para = 0, []
    state = {'para': False}   # True while the last thing written is a paragraph

    def flush():
        if para:
            out.append(inline(' '.join(para)))
            out.append('')
            para.clear()
            state['para'] = True

    tcount = 0
    while i < len(lines):
        l = lines[i]
        if l.startswith('> NOTE') or l.startswith('>'):
            flush(); i += 1; continue
        if l.startswith('# '):
            flush(); i += 1; continue
        if l.startswith('## ') or l.startswith('### '):
            flush()
            lvl = 'section' if l.startswith('## ') else 'subsection'
            title = l.split(' ', 1)[1].strip()
            label = heading_label(title)
            out += [f'\\{lvl}{{{inline(title, True)}}}', f'\\label{{{label}}}', '']
            state['para'] = False
            i += 1; continue
        if l.startswith('```'):
            flush(); state['para'] = False
            j = i + 1
            block = []
            while j < len(lines) and not lines[j].startswith('```'):
                block.append(lines[j]); j += 1
            if j == len(lines):
                WARN.append(f'code block opened on line {i + 1} is never closed')
            if is_tree(block):
                out += tree(block)
            else:
                code = []
                for t in block:
                    for a, b in TREE.items():
                        t = t.replace(a, b)
                    code.append(t.replace('–', '-'))
                    if len(t) > 72:
                        WARN.append(f'code line longer than 72 characters, it will overflow: {t[:40]}...')
                out += [r'\begin{Verbatim}'] + code + [r'\end{Verbatim}', '']
            i = j + 1; continue
        if l.startswith('$$'):
            # Display math belongs to the paragraph around it: no blank line before it, and none
            # after it when the next line continues the sentence ("where ...", "and ...").
            flush()
            if state['para']:
                while out and out[-1] == '':
                    out.pop()
            if l.strip() != '$$' and l.strip().endswith('$$') and len(l.strip()) > 4:
                eq = [l.strip()[2:-2]]
                i += 1
            else:
                j = i + 1; eq = []
                while j < len(lines) and not lines[j].strip().startswith('$$'):
                    eq.append(lines[j]); j += 1
                if j == len(lines):
                    WARN.append(f'display equation opened on line {i + 1} is never closed')
                i = j + 1
            out += [r'\begin{equation}'] + eq + [r'\end{equation}']
            k = i
            while k < len(lines) and not lines[k].strip():
                k += 1
            nxt = lines[k].strip() if k < len(lines) else ''
            if not (nxt[:1].islower() or nxt[:1] in ',.;:'):
                out.append('')
                state['para'] = False
            continue
        m = FIG_LINE.match(l)
        if m:
            flush()
            path, cap = m.group(1), m.group(2)
            label = fig_label(path)
            out += [r'\begin{figure}[htbp]', r'\centering',
                    r'\includegraphics[width=\textwidth]{' + path.rsplit('.', 1)[0] + '}',
                    caption_cmd(cap), r'\label{' + label + '}',
                    r'\end{figure}', '']
            state['para'] = False
            i += 1; continue
        m = PLACEHOLDER.match(l)
        if m:   # a figure that does not exist yet: visible, unnumbered, not in the List of Figures
            flush()
            WARN.append(f'figure placeholder (no file yet): {m.group(1)[:50]}')
            # not a float: a figure environment without \caption is an error under hypcap
            out += [r'\begin{center}',
                    r'\fbox{\parbox{0.9\linewidth}{\centering\small\textbf{FIGURE PLACEHOLDER}\\ '
                    + inline(m.group(1), True) + '}}', r'\end{center}', '']
            state['para'] = False
            i += 1; continue
        m = LIST_ITEM.match(l)
        if m:
            flush()
            env = 'enumerate' if m.group(2)[0].isdigit() else 'itemize'
            items = []
            while i < len(lines):
                mm = LIST_ITEM.match(lines[i])
                if mm and (mm.group(2)[0].isdigit()) == (env == 'enumerate'):
                    items.append([mm.group(3).strip()])
                elif lines[i].startswith((' ', '\t')) and lines[i].strip() and items:
                    items[-1].append(lines[i].strip())       # continuation of the item
                else:
                    break
                i += 1
            out += [rf'\begin{{{env}}}'] + [r'\item ' + inline(' '.join(t)) for t in items] + [rf'\end{{{env}}}', '']
            state['para'] = False
            continue
        if l.startswith('Table: '):
            flush()
            cap = l[7:]
            j = i + 1
            while j < len(lines) and not lines[j].startswith('|'):
                j += 1
            rows = []
            while j < len(lines) and lines[j].startswith('|'):
                rows.append(lines[j]); j += 1
            out.append(table(cap, rows, tab_labels[tcount])); tcount += 1
            state['para'] = False
            i = j; continue
        if l.startswith('|'):   # a table without its "Table:" line: keep it, visibly
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append(lines[i]); i += 1
            WARN.append('table without a "Table: caption" line (rendered with MISSING CAPTION)')
            out.append(table('MISSING CAPTION.', rows, f'tab:missing-{i}'))
            state['para'] = False
            continue
        if not l.strip():
            flush(); i += 1; continue
        para.append(l.strip())
        i += 1
    flush()
    tex = '\n'.join(out)
    # "Figure 3.4" / "Table A.2" -> \ref, through the index of every draft (own chapter first)
    index = dict(FLOATS)
    if chapter:
        index.update({('Figure', chapter, n): lab for n, lab in enumerate(fig_labels, 1)})
        index.update({('Table', chapter, n): lab for n, lab in enumerate(tab_labels, 1)})

    def ref(m):
        key = (m.group(1), m.group(2), int(m.group(3)))
        if key in index:
            return f'{m.group(1)}~\\ref{{{index[key]}}}'
        WARN.append(f'unknown reference "{m.group(0)}" (no such figure/table in the drafts)')
        return m.group(0)
    tex = re.sub(r'\b(Figure|Table) (\d+|[A-D])\.(\d+)(?![\d.]*\d)', ref, tex)
    return tex + '\n\\end{document}\n'


# Front matter: the title and the signature block of the template around the converted text.
FRONT = {
    'abstract.md': ('ABSTRACT', '\\begin{flushright}\n\\begin{tabular}{@{}c@{}}\nStudent\\\\\n'
                    '\\textit{(Signature and full name)}\n\\end{tabular}\n\\end{flushright}\n'),
    'acknowledgement.md': ('ACKNOWLEDGMENT', ''),
}


def front_matter(tex, name):
    title, end = FRONT[name]
    head = ('\\begin{document}\n\\begin{center}\n    \\Large{\\textbf{%s}}\\\\\n\\end{center}\n'
            '\\vspace{1cm}\n' % title)
    return tex.replace('\\begin{document}\n', head, 1).replace('\\end{document}', end + '\\end{document}')


if __name__ == '__main__':
    src, dst = sys.argv[1:3]
    folder = os.path.dirname(os.path.abspath(src))
    INDEX.update(heading_index(folder))
    FLOATS.update(float_index(folder))
    tex = convert(open(src).read(), chapter_id(src))
    if os.path.basename(src) in FRONT:
        tex = front_matter(tex, os.path.basename(src))
    open(dst, 'w').write(tex)
    for w in dict.fromkeys(WARN):
        print(f'  WARNING {os.path.basename(src)}: {w}')
    print('wrote', dst)
