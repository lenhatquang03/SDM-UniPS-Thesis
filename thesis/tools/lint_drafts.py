"""Check the Markdown drafts against thesis/FORMAT_RULES.md before they are converted.

Usage:  python lint_drafts.py [DRAFT.md ...]     (default: every draft in thesis/drafts with text)
        python lint_drafts.py --codes             list the checks

Prints one line per problem, `file:line: CODE message`, and exits with status 1 if there is any
error (E...). Warnings (W...) are printed but do not fail. tools/build.sh runs this first and
stops on errors (build.sh -f builds anyway, for a work-in-progress preview).

A line can opt out of specific checks with an HTML comment, which md2tex.py removes:
    ... the K-means baseline ... <!-- lint-ok: E02 -->
Use it only for a true false positive, never to silence a real violation.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import md2tex  # noqa: E402
from citations import CITE  # noqa: E402

THESIS = os.path.dirname(HERE)
DRAFTS = os.path.join(THESIS, 'drafts')
MANUSCRIPT = os.path.join(THESIS, 'manuscript')

CODES = {
    'E01': 'heading: one "# " chapter title from the known list; levels "##" and "###" only',
    'E02': 'symbol outside math: write $K = 10$, $R$, not K = 10, R',
    'E03': 'size with the letter x: write 512 × 512 (or $512 \\times 512$)',
    'E04': 'number style: four digits plain (2048), five or more with a comma (34,921)',
    'E05': 'figure line: [FIGURE: Figure/file — caption.] with an existing file and a final full stop',
    'E06': 'table: "Table: caption." line right above, same number of cells in every row',
    'E07': 'reference: unknown Figure/Table number, [[heading]] or [citation]; numeric "Section 3.1" '
           'or plural "Figures 3.1"',
    'E08': 'every figure and table is referred to in the text',
    'E09': 'character the template cannot typeset safely (Greek and math symbols go in $...$)',
    'E10': 'unbalanced $, ` or ** on a line',
    'E11': 'Markdown the converter does not support (images, links, HTML, ####, ---, ***)',
    'E12': 'code block: closed, lines of at most 72 characters (directory trees excepted)',
    'E13': 'display math ($$) not closed',
    'E14': 'front matter: abstract 200-350 words, acknowledgment 100-150 words, one paragraph',
    'W01': 'list: the template asks for prose, or (i), (ii), (iii) inside a sentence',
    'W02': 'terminology: "object", not "scene", for the training unit',
    'W03': 'spaced hyphen used as a dash: use — (or – for ranges)',
    'W04': 'figure placeholder: no file yet',
    'W05': 'table caption longer than one sentence',
    'W06': 'chapter without an overview paragraph before its first section',
    'W07': 'quote line that is not "> NOTE:" (dropped from the thesis)',
}

# characters md2tex/LaTeX handle: the converter's map, typographic quotes, degree, and the
# Latin letters (incl. Vietnamese) that the T5 encoding covers
SAFE_CHARS = set(md2tex.UNICODE) | set('“”‘’°')
LATIN = [(0x00C0, 0x024F), (0x1EA0, 0x1EF9)]


def safe_char(ch):
    o = ord(ch)
    return o < 128 or ch in SAFE_CHARS or any(a <= o <= b for a, b in LATIN)


def mask(text):
    """Blank out math, code, figure paths, [[refs]] and [citations], keeping positions."""
    def blank(m):
        return ' ' * len(m.group(0))
    text = re.sub(r'<!--.*?-->', blank, text)
    text = re.sub(r'`[^`]*`', blank, text)
    text = re.sub(r'(?<!\\)\$[^$]*\$', blank, text)
    text = re.sub(r'\[\[[^\]]*\]\]', blank, text)
    text = re.sub(r'\[FIGURE: Figure/\S+', blank, text)
    text = re.sub(r'\[[A-Z][^\[\]]*?\d{4}[^\[\]]*\]', blank, text)
    return text


class Lint:
    def __init__(self, path, floats, headings):
        self.path, self.floats, self.headings = path, floats, headings
        self.rel = os.path.relpath(path, os.getcwd())
        self.problems = []

    def add(self, n, code, msg, line=''):
        m = re.search(r'<!--\s*lint-ok(?::\s*([\w, ]+))?\s*-->', line)
        if m and (m.group(1) is None or code in re.split(r'[,\s]+', m.group(1))):
            return
        self.problems.append((n, code, msg))

    def run(self):
        with open(self.path, encoding='utf-8') as fh:
            lines = fh.read().split('\n')
        cid = md2tex.chapter_id(self.path)
        figs, tabs = md2tex.float_labels(lines, cid)
        math_letters = set()
        for l in lines:
            if not l.startswith('>'):
                math_letters |= set(re.findall(r'\$([A-Za-z])(?=[\s=_^$,)])', l))
        math_letters -= set('aAI')

        in_code, code_start, code_lines = False, 0, []
        in_math, math_start = False, 0
        titles, seen_section, overview = 0, False, False
        prose = []      # (line number, masked text) of running text, for E08
        for n, raw in enumerate(lines, 1):
            l = raw.rstrip('\n')
            # ---- fenced code
            if l.startswith('```'):
                if not in_code:
                    in_code, code_start, code_lines = True, n, []
                else:
                    in_code = False
                    if not md2tex.is_tree(code_lines):
                        for k, c in enumerate(code_lines):
                            if len(c) > 72:
                                self.add(code_start + 1 + k, 'E12',
                                         f'code line of {len(c)} characters (max 72)', c)
                continue
            if in_code:
                code_lines.append(l)
                continue
            # ---- display math
            if l.strip().startswith('$$'):
                one_line = l.strip() != '$$' and l.strip().endswith('$$') and len(l.strip()) > 4
                if not one_line:
                    in_math, math_start = (not in_math), n
                self.check_chars(n, l, math=True)
                continue
            if in_math:
                self.check_chars(n, l, math=True)
                continue
            # ---- reviewer notes and other quotes
            if l.startswith('>'):
                if not l.startswith('> NOTE'):
                    self.add(n, 'W07', 'quote line is dropped from the thesis; start it with "> NOTE:"', l)
                continue
            if not l.strip():
                continue
            # ---- headings
            if l.startswith('#'):
                level = len(l) - len(l.lstrip('#'))
                title = re.sub(r'<!--.*?-->', '', l[level:]).strip()   # a lint-ok marker is not part of it
                if level == 1:
                    titles += 1
                    if title not in md2tex.CHAPTER_LABELS and os.path.basename(self.path) not in FRONT_WORDS:
                        self.add(n, 'E01', f'chapter title "{title}" is not in md2tex.CHAPTER_LABELS', l)
                elif level > 3:
                    self.add(n, 'E01', f'heading level {level}: only ##, ### are allowed', l)
                else:
                    seen_section = True
                self.check_text(n, l, math_letters)
                continue
            if not seen_section and titles:
                overview = True
            # ---- figures
            if l.startswith('[FIGURE:'):
                m = md2tex.FIG_LINE.match(l)
                if m:
                    path, cap = m.group(1), m.group(2)
                    if not os.path.exists(os.path.join(MANUSCRIPT, path)):
                        self.add(n, 'E05', f'figure file {path} does not exist in thesis/manuscript/', l)
                    if ' — ' not in l:
                        self.add(n, 'E05', 'separate the file and the caption with " — "', l)
                    if not cap.rstrip().endswith('.'):
                        self.add(n, 'E05', 'caption must end with a full stop', l)
                    self.check_text(n, '[FIGURE: Figure/x — ' + cap + ']', math_letters, raw=l)
                elif md2tex.PLACEHOLDER.match(l):
                    self.add(n, 'W04', 'figure placeholder (renders as a framed box, unnumbered)', l)
                else:
                    self.add(n, 'E05', 'malformed figure line', l)
                continue
            # ---- tables
            if l.startswith('Table: '):
                if not l.rstrip().endswith('.'):
                    self.add(n, 'E06', 'table caption must end with a full stop', l)
                if len(re.findall(r'[.!?](\s|$)', md2tex.re.sub(r'`[^`]*`|\$[^$]*\$', '', l[7:]))) > 1:
                    self.add(n, 'W05', 'table caption has more than one sentence', l)
                k = n
                while k < len(lines) and not lines[k].strip():
                    k += 1
                if k >= len(lines) or not lines[k].startswith('|'):
                    self.add(n, 'E06', '"Table:" line is not followed by a table', l)
                self.check_text(n, l[7:], math_letters, raw=l)
                continue
            if l.startswith('|'):
                prev = n - 2
                while prev >= 0 and lines[prev].startswith('|'):
                    prev -= 1
                while prev >= 0 and not lines[prev].strip():
                    prev -= 1
                if prev < 0 or not lines[prev].startswith('Table: '):
                    self.add(n, 'E06', 'table without a "Table: caption." line above it', l)
                cells = len(l.strip().strip('|').split('|'))
                first = n - 1
                while first > 0 and lines[first - 1].startswith('|'):
                    first -= 1
                ncols = len(lines[first].strip().strip('|').split('|'))
                if cells != ncols:
                    self.add(n, 'E06', f'row has {cells} cells, the header has {ncols}', l)
                if not re.fullmatch(r'\|?(\s*:?-+:?\s*\|)+\s*:?-*:?\s*\|?', l.strip()):
                    self.check_text(n, l, math_letters)
                    prose.append((n, l))
                continue
            # ---- lists
            if md2tex.LIST_ITEM.match(l):
                self.add(n, 'W01', 'list item: prefer prose or an inline (i), (ii) enumeration', l)
            # ---- running text
            self.check_text(n, l, math_letters)
            prose.append((n, l))

        if in_code:
            self.add(code_start, 'E12', 'code block is never closed')
        if in_math:
            self.add(math_start, 'E13', 'display equation is never closed')
        if titles != 1:
            self.add(1, 'E01', f'{titles} chapter titles ("# "); exactly one is required')
        front = FRONT_WORDS.get(os.path.basename(self.path))
        if front:
            words = sum(len(t.split()) for _, t in prose)
            if not front[0] <= words <= front[1] or len(prose) != 1:
                self.add(1, 'E14', f'{words} words in {len(prose)} paragraph(s); {front[0]}-{front[1]} words in one are required')
        if titles and not overview and not front and any(p for p in prose):
            self.add(1, 'W06', 'no overview paragraph between the chapter title and its first section')

        # E08: every own figure/table referred to in the text (outside its caption)
        text = ' '.join(t for _, t in prose)
        if cid:
            for kind, labs in (('Figure', figs), ('Table', tabs)):
                for k in range(1, len(labs) + 1):
                    if not re.search(rf'\b{kind} {cid}\.{k}(?!\d)', text):
                        self.add(1, 'E08', f'{kind} {cid}.{k} ({labs[k - 1]}) is never referred to in the text')
        return self.problems

    def check_chars(self, n, l, math=False):
        bad = sorted({ch for ch in l if not safe_char(ch)})
        if bad:
            where = 'in an equation: use the LaTeX command' if math else 'put it in $...$ as a LaTeX command'
            self.add(n, 'E09', f'character(s) {"".join(bad)!r} ({where})', l)

    def check_text(self, n, l, math_letters, raw=None):
        raw = raw or l
        self.check_chars(n, re.sub(r'`[^`]*`', '', l))
        m = mask(l)
        # E10 balance (on the unmasked line)
        body = re.sub(r'`[^`]*`', '', l)
        if len(re.findall(r'(?<!\\)\$', body.replace('$$', ''))) % 2:
            self.add(n, 'E10', 'odd number of $ on the line', raw)
        if l.count('`') % 2:
            self.add(n, 'E10', 'odd number of ` on the line', raw)
        if re.sub(r'`[^`]*`|\$[^$]*\$', '', l).count('**') % 2:
            self.add(n, 'E10', 'odd number of ** on the line', raw)
        # E11 unsupported Markdown
        if re.search(r'!\[[^\]]*\]\(', m) or re.search(r'\]\([^)]*\)', m):
            self.add(n, 'E11', 'Markdown image/link: not supported (cite or name the source instead)', raw)
        if re.search(r'<[a-zA-Z/][^>]*>', m):
            self.add(n, 'E11', 'HTML tag: not supported', raw)
        if re.fullmatch(r'\s*(-{3,}|\*{3,}|_{3,}|={3,})\s*', l) or '***' in m:
            self.add(n, 'E11', 'horizontal rule or *** emphasis: not supported', raw)
        # E02 symbols outside math
        for mm in re.finditer(r'(?<![\w\\/.-])([A-Za-z])\s*=\s*[-−\d($]', m):
            self.add(n, 'E02', f'"{mm.group(0).strip()}" outside math: write ${mm.group(0).strip()}...$', raw)
        for mm in re.finditer(r"(?<![\w\\/.@#'’-])([A-Za-z])(?![\w@#'’-])(?!\.\w)", m):
            ch = mm.group(1)
            before = m[:mm.start()].rstrip().split(' ')[-1] if m[:mm.start()].strip() else ''
            # "(i)", "(v)", "(x)": inline enumerations, which FORMAT_RULES section 4 asks for
            if m[mm.start() - 1:mm.start()] == '(' and m[mm.end():mm.end() + 1] == ')' and ch in 'ivx':
                continue
            if ch in math_letters and before.lower() not in (
                    'model', 'variant', 'run', 'appendix', 'chapter', 'section', 'marker', 'phase', 'type'):
                self.add(n, 'E02', f'symbol "{ch}" outside math: write ${ch}$', raw)
        # E03 x for times
        for mm in re.finditer(r'\d\s*x\s*\d', m):
            self.add(n, 'E03', f'"{mm.group(0)}": use × for sizes', raw)
        # E04 numbers
        for mm in re.finditer(r'(?<![\d.,])\d,\d{3}(?![\d,])', m):
            self.add(n, 'E04', f'"{mm.group(0)}": four-digit numbers take no comma', raw)
        for mm in re.finditer(r'(?<![\d.,])\d{5,}(?![\d.,])', m):
            self.add(n, 'E04', f'"{mm.group(0)}": five or more digits take a thousands comma', raw)
        # E07 references
        for mm in re.finditer(r'\b(Figure|Table) (\d+|[A-D])\.(\d+)(?![\d.]*\d)', m):
            key = (mm.group(1), mm.group(2), int(mm.group(3)))
            if key not in self.floats:
                self.add(n, 'E07', f'"{mm.group(0)}" does not exist in the drafts', raw)
        for mm in re.finditer(r'\b(Figures|Tables) \d', m):
            self.add(n, 'E07', f'"{mm.group(0)}...": repeat the word ("Figure 3.1 and Figure 3.2"), '
                     'only the singular form is linked', raw)
        for mm in re.finditer(r'\bSections? \d', m):
            self.add(n, 'E07', f'"{mm.group(0)}...": refer to a section by its heading, [[Heading]]', raw)
        for ref in re.findall(r'\[\[(.+?)\]\]', l):
            if ref not in self.headings:
                self.add(n, 'E07', f'unknown cross-reference [[{ref}]] (no such heading)', raw)
        for c in re.findall(r'\[([A-Z][^\[\]]*?\d{4}[^\[\]]*)\]', l):
            if c not in CITE:
                self.add(n, 'E07', f'unknown citation [{c}]: add it to tools/citations.py and reference.bib', raw)
        # warnings
        if re.search(r'\bscenes?\b', m, re.I):
            self.add(n, 'W02', '"scene": the training unit is an "object"', raw)
        if re.search(r'\w - \w', m):
            self.add(n, 'W03', 'spaced hyphen used as a dash', raw)


# word limits of guidelines/Chapter/0_2_Acknowledgment.tex and 0_3_Abstract.tex
FRONT_WORDS = {'abstract.md': (200, 350), 'acknowledgement.md': (100, 150)}


def drafts_with_text():
    out = []
    for f in sorted(os.listdir(DRAFTS)):
        if not f.endswith('.md') or f in ('README.md', 'REVISION_RULES.md'):
            continue
        p = os.path.join(DRAFTS, f)
        with open(p, encoding='utf-8') as fh:
            if any(l.strip() and not l.startswith(('#', '>')) for l in fh):
                out.append(p)
    return out


def main(argv):
    if '--codes' in argv:
        for k, v in CODES.items():
            print(f'{k}  {v}')
        return 0
    paths = [os.path.abspath(a) for a in argv if not a.startswith('-')] or drafts_with_text()
    floats = md2tex.float_index(DRAFTS)
    headings = md2tex.heading_index(DRAFTS)
    errors = warnings = 0
    for p in paths:
        lint = Lint(p, floats, headings)
        for n, code, msg in sorted(lint.run()):
            print(f'{lint.rel}:{n}: {code} {msg}')
            if code.startswith('E'):
                errors += 1
            else:
                warnings += 1
    print(f'[lint] {len(paths)} draft(s): {errors} error(s), {warnings} warning(s)')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
