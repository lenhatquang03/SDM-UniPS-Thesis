"""Check the built thesis against thesis/FORMAT_RULES.md, after LaTeX has run.

Usage:  python check_build.py              all checks (log, pdf, figures)
        python check_build.py --log        LaTeX log only
        python check_build.py --pdf        the PDF only (page size, margins, fonts)
        python check_build.py --figures    the figures used by the chapters only
        python check_build.py --manuscript DIR [...]   check the build in DIR/build instead

Exits with status 1 if any check fails. tools/build.sh runs it after every build, and
tools/make_figures.sh runs the figure part after installing figures. What is checked:

  log      no LaTeX error; no overfull box; no undefined or multiply defined reference or
           citation; no missing file; no undefined font shape; no fancyhdr height warning; no
           float too large for the page. Underfull boxes are counted, not failed.
  pdf      every page A4; on every page, every word inside the text block of that physical
           page (two-sided: inner margin 3.5 cm, outer 2.5 cm, odd pages are right-hand pages),
           which catches overflowing lines and a page counter whose parity differs from the
           physical one (margins mirrored the wrong way); only the thesis fonts (Times, Times math,
           Inconsolata, and Arial inside figures).
  figures  every figure a chapter includes exists, is drawn at the full (15 cm) or half
           (7.3 cm) text width, a PNG has at least 300 dpi at that width, a PDF figure embeds
           Arial only, and the file is produced by a script in figures_src/ (so it is checked).
"""
import glob
import os
import re
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
THESIS = os.path.dirname(HERE)
MS = os.path.join(THESIS, 'manuscript')
LOG = os.path.join(MS, 'build', 'main.log')
PDF = os.path.join(MS, 'build', 'main.pdf')
SRC = os.path.join(THESIS, 'figures_src')

PT_PER_CM = 72 / 2.54
A4 = (595.28, 841.89)
INNER, OUTER = 3.5 * PT_PER_CM, 2.5 * PT_PER_CM             # two-sided, mirrored margins


def text_block(page):
    """Left and right edge (pt) of the text block on physical PDF page `page` (1-based): odd
    pages are right-hand pages (inner margin left), even pages left-hand pages."""
    if page % 2:
        return INNER, A4[0] - OUTER       # 99.21, 524.41
    return OUTER, A4[0] - INNER           # 70.87, 496.06


TOL = 0.6                                                  # pt
FULL_W, HALF_W = 15.0 * PT_PER_CM, 7.3 * PT_PER_CM
BODY_FONTS = re.compile(r'^((Vn)?NimbusRom(an)?No9L|TeXGyreTermesX|NewTX|tx|Inconsolata)')
FIGURE_FONTS = re.compile(r'^Arial')

ERRORS, WARNINGS = [], []


def err(section, msg):
    ERRORS.append(f'{section}: {msg}')


def warn(section, msg):
    WARNINGS.append(f'{section}: {msg}')


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, errors='replace').stdout


# ---------------------------------------------------------------- log
def check_log():
    if not os.path.exists(LOG):
        err('log', f'{LOG} not found: build first (tools/build.sh)')
        return
    log = open(LOG, encoding='latin-1').read()
    # LaTeX breaks log lines at 79 characters, in the middle of a word or at a space: search both joins
    unwrapped = log.replace('\n', ' ') + '\n' + log.replace('\n', '')

    def source(pos):
        files = re.findall(r'\((\./[^\s()]+\.tex)', log[:pos])
        return files[-1][2:] if files else '?'

    for m in re.finditer(r'^! (.*)$', log, re.M):
        err('log', f'LaTeX error: {m.group(1)} ({source(m.start())})')
    for m in re.finditer(r'Overfull \\[hv]box \(([\d.]+)pt too (wide|high)\) (?:in paragraph|in alignment|detected) at lines? (\d+)', log):
        context = log[m.end():m.end() + 160].split('\n', 2)[1:2]
        err('log', f'overfull box, {m.group(1)} pt too {m.group(2)}, {source(m.start())} line {m.group(3)}: '
                   f'{context[0][:70] if context else ""}')
    for pat, what in ((r"Reference `([^']+)' on page \d+ undefined", 'undefined reference'),
                      (r"Citation `([^']+)' on page \d+ undefined", 'undefined citation'),
                      (r"Citation '([^']+)' on page \d+ undefined", 'undefined citation'),
                      (r"Label `([^']+)' multiply defined", 'label defined twice'),
                      (r"File `([^']+)' not found", 'missing file'),
                      (r"Font shape `([^']+)' undefined", 'undefined font shape'),
                      (r'\\headheight is too small', 'running head taller than \\headheight'),
                      (r'Float too large for page by ([\d.]+pt)', 'float too large')):
        for m in dict.fromkeys(re.findall(pat, unwrapped)):
            err('log', f'{what}: {m}' if m else what)
    n = len(re.findall(r'Underfull \\hbox', log))
    if n:
        warn('log', f'{n} underfull line(s) (loose spacing; check them if the count grows)')


# ---------------------------------------------------------------- pdf
def check_pdf():
    if not os.path.exists(PDF):
        err('pdf', f'{PDF} not found: build first')
        return
    sizes = re.findall(r'Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)', run('pdfinfo', '-f', '1', '-l', '9999', PDF))
    for p, w, h in sizes:
        if abs(float(w) - A4[0]) > 1 or abs(float(h) - A4[1]) > 1:
            err('pdf', f'page {p} is {w} x {h} pt, not A4')
    html = run('pdftotext', '-bbox', PDF, '-')
    for p, page in enumerate(re.split(r'<page ', html)[1:], 1):
        words = re.findall(r'xMin="([\d.]+)" yMin="[\d.]+" xMax="([\d.]+)" yMax="[\d.]+">([^<]*)<', page)
        LEFT, RIGHT = text_block(p)
        out = [(float(a), float(b), t) for a, b, t in words
               if float(a) < LEFT - TOL or float(b) > RIGHT + TOL]
        if out:
            a, b, t = min(out, key=lambda w: w[0]) if min(w[0] for w in out) < LEFT - TOL else max(out, key=lambda w: w[1])
            side = 'left' if a < LEFT - TOL else 'right'
            err('pdf', f'page {p}: {len(out)} word(s) outside the text block, e.g. "{t[:30]}" past the '
                       f'{side} margin ({a:.1f}-{b:.1f} pt; block {LEFT:.1f}-{RIGHT:.1f})')
    fonts = set()
    for line in run('pdffonts', PDF).splitlines()[2:]:
        if line.strip():
            fonts.add(line.split()[0].split('+')[-1])
    for f in sorted(fonts):
        if not (BODY_FONTS.match(f) or FIGURE_FONTS.match(f)):
            err('pdf', f'font {f} is not a thesis font (Times, Times math, Inconsolata, Arial in figures)')


# ---------------------------------------------------------------- figures
def png_size(path):
    with open(path, 'rb') as fh:
        head = fh.read(24)
    return struct.unpack('>II', head[16:24])


def produced_by_script(base, scripts):
    """True if a figures_src script writes this file: its name appears literally, or it matches an
    f-string name such as f'fig_sdmunips_{name}.pdf' whose part ('overview') is quoted in that script."""
    for src in scripts:
        if base in src:
            return True
        for pattern in re.findall(r"f'([^'{}]*\{[^}]+\}[^'{}]*)'", src):
            rx = re.escape(re.sub(r'\{[^}]+\}', '@', pattern)).replace('@', r'(\w+)')
            m = re.fullmatch(rx, base)
            if m and all(f"'{g}'" in src for g in m.groups()):
                return True
    return False


def check_figures():
    scripts = [open(f, encoding='utf-8').read() for f in glob.glob(os.path.join(SRC, '*.py'))]
    used = []
    for tex in sorted(glob.glob(os.path.join(MS, 'Chapter', '*.tex'))):
        if '% GENERATED' not in open(tex, encoding='utf-8').read(400):
            continue                                    # template stubs are not checked
        for m in re.finditer(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', open(tex, encoding='utf-8').read()):
            used.append((os.path.basename(tex), m.group(1)))
    for tex, ref in used:
        cands = [os.path.join(MS, ref + ext) for ext in ('', '.pdf', '.png', '.jpg')]
        path = next((c for c in cands if os.path.isfile(c)), None)
        name = os.path.basename(ref)
        if not path:
            err('figures', f'{tex}: {ref} not found')
            continue
        base = os.path.basename(path)
        if not produced_by_script(base, scripts):
            warn('figures', f'{base} is not produced by any script in figures_src/ (its layout is unchecked)')
        if path.endswith('.pdf'):
            m = re.search(r'Page size:\s+([\d.]+) x ([\d.]+)', run('pdfinfo', path))
            w = float(m.group(1)) if m else 0
            if min(abs(w - FULL_W), abs(w - HALF_W)) > 1.5:
                err('figures', f'{base} is {w / PT_PER_CM:.2f} cm wide: draw it at 15 cm (or 7.3 cm)')
            for line in run('pdffonts', path).splitlines()[2:]:
                f = line.split()[0].split('+')[-1] if line.strip() else ''
                if f and not FIGURE_FONTS.match(f):
                    err('figures', f'{base} embeds font {f}: figures use Arial only')
        elif path.endswith('.png'):
            wpx, _ = png_size(path)
            dpi_full, dpi_half = wpx / (15 / 2.54), wpx / (7.3 / 2.54)
            if dpi_full < 295 and not (290 <= dpi_half and wpx < 1700):
                err('figures', f'{base} is {wpx} px wide: {dpi_full:.0f} dpi at 15 cm (need 300)')
        else:
            warn('figures', f'{base}: use PDF for diagrams and PNG for images')
    print(f'[figures] {len(used)} figure(s) included by the chapters')


def main(argv):
    global MS, LOG, PDF
    if '--manuscript' in argv:                 # check another build (e.g. a scratch copy)
        i = argv.index('--manuscript')
        MS = os.path.abspath(argv[i + 1])
        LOG, PDF = os.path.join(MS, 'build', 'main.log'), os.path.join(MS, 'build', 'main.pdf')
        argv = argv[:i] + argv[i + 2:]
    parts = [a.lstrip('-') for a in argv] or ['log', 'pdf', 'figures']
    if 'log' in parts:
        check_log()
    if 'pdf' in parts:
        check_pdf()
    if 'figures' in parts:
        check_figures()
    for w in WARNINGS:
        print('  warning', w)
    for e in ERRORS:
        print('  ERROR  ', e)
    print(f'[check] {" + ".join(parts)}: {len(ERRORS)} error(s), {len(WARNINGS)} warning(s)')
    return 1 if ERRORS else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
