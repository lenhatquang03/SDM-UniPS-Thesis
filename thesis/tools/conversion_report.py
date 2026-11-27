"""Summarise the conversion of one chapter, so the result can be reviewed at a glance.

Usage:  python conversion_report.py CHAPTER [--open]      CHAPTER: 1-9 or A-D

Run by tools/build.sh after it has built the thesis and cut out chapter_<N>_preview.pdf. Writes,
next to the previews (Desktop/thesis_documentation/ unless THESIS_PREVIEW_DIR is set):

  chapter_<N>_report.md   status (in format or not), sections, figures and tables with their page
                          numbers and list captions, what is still open in the draft (NOTE lines,
                          lint warnings, converter warnings), and the build check
  chapter_<N>_pages.png   every page of the chapter as a thumbnail, for a quick visual scan

--open also opens the chapter preview PDF and the page sheet on Windows (explorer.exe).
"""
import contextlib
import datetime
import glob
import io
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_build  # noqa: E402
import lint_drafts  # noqa: E402
import md2tex  # noqa: E402

THESIS = os.path.dirname(HERE)
DRAFTS = os.path.join(THESIS, 'drafts')
BUILD = os.path.join(THESIS, 'manuscript', 'build')
PREVIEW = os.environ.get('THESIS_PREVIEW_DIR', '/mnt/c/Users/Quang/Desktop/thesis_documentation')


def clean(tex):
    """LaTeX caption/heading text -> readable plain text."""
    t = re.sub(r'\\ignorespaces\s*|\\blx@tocontentsinit\s*\{\d+\}|\\protect\s*', '', tex)
    t = re.sub(r'~?\\cite\s*\{([^}]*)\}', r' [\1]', t)
    t = re.sub(r'\\path\s*\{([^}]*)\}', r'`\1`', t)
    for a, b in ((r'\times', '×'), ('--', '–'), (r'\_', '_'), (r'\#', '#'), (r'\%', '%'), (r'\&', '&'),
                 ('~', ' '), ('``', '"'), ("''", '"')):
        t = t.replace(a, b)
    t = re.sub(r'\\[a-zA-Z]+\s*', '', t).replace('$', '')
    return re.sub(r'\s+', ' ', t.replace('{', '').replace('}', '')).strip()


def draft_for(chapter):
    for f in sorted(os.listdir(DRAFTS)):
        if f.endswith('.md') and md2tex.chapter_id(f) == chapter:
            return os.path.join(DRAFTS, f)
    return None


def contents(chapter):
    """Sections and subsections of the chapter, from build/main.toc: (number, title, page)."""
    toc = open(os.path.join(BUILD, 'main.toc'), encoding='latin-1').read()
    out, inside = [], False
    for kind, num, title, page in re.findall(
            r'\\contentsline \{(chapter|section|subsection)\}\{\\numberline \{([^}]*)\}(.*?)\}\{([^}]*)\}\{', toc):
        if kind == 'chapter':
            inside = (num == chapter)
            continue
        if inside:
            out.append((num, clean(title), page))
    return out


def floats(chapter, ext):
    path = os.path.join(BUILD, 'main.' + ext)
    if not os.path.exists(path):
        return []
    text = open(path, encoding='latin-1').read()
    out = []
    for m in re.finditer(r'\\contentsline \{(?:figure|table)\}\{\\numberline \{([^}]*)\}(.*)\}\{([^}]*)\}\{[^}]*\}%', text):
        if m.group(1).split('.')[0] == chapter:
            out.append((m.group(1), m.group(3), clean(m.group(2))))
    return out


def quiet(fn, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        status = fn(*args)
    return status, buf.getvalue()


def page_sheet(pdf, png):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(['pdftoppm', '-r', '40', '-png', pdf, os.path.join(d, 'p')], check=True)
        pages = sorted(glob.glob(os.path.join(d, 'p-*.png')))
        subprocess.run(['montage', '-label', '%t', *pages, '-tile', '6x', '-geometry', '+6+6',
                        '-pointsize', '10', '-background', '#B0B0B0', png], check=True)
    return len(pages)


def main(argv):
    chapter = next((a.upper() for a in argv if not a.startswith('-')), None)
    if not chapter:
        print(__doc__)
        return 2
    draft = draft_for(chapter)
    pdf = os.path.join(PREVIEW, f'chapter_{chapter}_preview.pdf')
    report = os.path.join(PREVIEW, f'chapter_{chapter}_report.md')
    sheet = os.path.join(PREVIEW, f'chapter_{chapter}_pages.png')

    # checks
    lint_status, lint_out = quiet(lint_drafts.main, [draft]) if draft else (0, '')
    check_status, check_out = quiet(check_build.main, [])
    md2tex.WARN.clear(); md2tex.INDEX.clear(); md2tex.FLOATS.clear()
    md2tex.INDEX.update(md2tex.heading_index(DRAFTS))
    md2tex.FLOATS.update(md2tex.float_index(DRAFTS))
    if draft:
        md2tex.convert(open(draft, encoding='utf-8').read(), chapter)
    conv_warn = list(dict.fromkeys(md2tex.WARN))
    notes = []
    if draft:
        for n, l in enumerate(open(draft, encoding='utf-8'), 1):
            if l.startswith('> NOTE'):
                notes.append((n, l[2:].strip()))
    lint_lines = [l for l in lint_out.splitlines() if re.search(r':\d+: [EW]\d\d ', l)]
    check_lines = [l.strip() for l in check_out.splitlines() if l.strip().startswith(('ERROR', 'warning'))]
    ok = lint_status == 0 and check_status == 0
    npages = page_sheet(pdf, sheet) if os.path.exists(pdf) else 0

    secs, figs, tabs = contents(chapter), floats(chapter, 'lof'), floats(chapter, 'lot')
    L = [f'# Chapter {chapter}: conversion report',
         '',
         f'Built {datetime.datetime.now():%Y-%m-%d %H:%M}. **Status: {"IN FORMAT" if ok else "NOT IN FORMAT"}**'
         + ('' if ok else ' (see "Build check" and "Lint" below)') + '.',
         '',
         f'- Preview: `{os.path.basename(pdf)}` ({npages} pages); page sheet: `{os.path.basename(sheet)}`',
         f'- Draft: `thesis/drafts/{os.path.basename(draft)}`' if draft else '- Draft: none found',
         f'- Whole thesis: `thesis_preview.pdf`',
         '', '## Contents', '', '| Section | Title | Page |', '|---|---|---|']
    L += [f'| {num} | {title} | {page} |' for num, title, page in secs] or ['| – | (no sections) | |']
    L += ['', f'## Figures ({len(figs)})', '', '| Figure | Page | Caption (as in the List of Figures) |', '|---|---|---|']
    L += [f'| {num} | {page} | {cap} |' for num, page, cap in figs] or ['| – | | (none) |']
    L += ['', f'## Tables ({len(tabs)})', '', '| Table | Page | Caption |', '|---|---|---|']
    L += [f'| {num} | {page} | {cap} |' for num, page, cap in tabs] or ['| – | | (none) |']
    L += ['', '## Still open in the draft', '']
    L += [f'- line {n}: {t}' for n, t in notes] or ['- no NOTE lines']
    L += ['', '## Lint (tools/lint_drafts.py)', '']
    L += [f'- {l.split("/")[-1]}' for l in lint_lines] or ['- clean']
    L += ['', '## Converter (tools/md2tex.py)', '']
    L += [f'- {w}' for w in conv_warn] or ['- no warnings']
    L += ['', '## Build check (tools/check_build.py, whole thesis)', '']
    L += [f'- {l}' for l in check_lines] or ['- clean']
    text = '\n'.join(L) + '\n'
    os.makedirs(PREVIEW, exist_ok=True)
    with open(report, 'w', encoding='utf-8') as fh:
        fh.write(text)
    print(text)
    print(f'== report: {report}\n== page sheet: {sheet}')
    if '--open' in argv:
        for f in (pdf, sheet):
            if os.path.exists(f):
                win = subprocess.run(['wslpath', '-w', f], capture_output=True, text=True).stdout.strip()
                subprocess.run(['explorer.exe', win], check=False)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
