"""Regression tests for md2tex.py and lint_drafts.py (stdlib only, runs in about a second).

Usage:  python test_format_tools.py [-q]

Each test pins one rule of thesis/FORMAT_RULES.md that the converter or the linter enforces, so a
later edit to either tool cannot silently break the format. tools/build.sh runs these before it
converts anything and stops if one fails. A new conversion rule or lint check gets a test here.
"""
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_build  # noqa: E402
import lint_drafts  # noqa: E402
import md2tex  # noqa: E402


def convert(md, chapter='3', floats=None, headings=None):
    md2tex.WARN.clear()
    md2tex.INDEX.clear()
    md2tex.FLOATS.clear()
    md2tex.INDEX.update(headings or {})
    md2tex.FLOATS.update(floats or {})
    return md2tex.convert(md, chapter)


def body(tex):
    return tex.split('% Layout and typography', 1)[1]


class Tables(unittest.TestCase):
    def test_narrow_table_keeps_natural_widths_and_booktabs(self):
        tex = convert('Table: Counts.\n\n| Dataset | Objects |\n|---|---|\n| MerlMix | 886 |\n| PolarPS | 2228 |\n')
        self.assertIn(r'\begin{tabular}{@{}lr@{}}', tex)          # numbers right-aligned
        for rule in (r'\toprule', r'\midrule', r'\bottomrule'):
            self.assertIn(rule, tex)
        self.assertNotIn(r'\hline', tex)
        self.assertNotIn('|', tex.split(r'\begin{tabular}')[1].split('}')[0])   # no vertical lines
        self.assertLess(tex.index(r'\caption'), tex.index(r'\begin{tabular}'))  # caption above

    def test_wide_table_wraps_and_fits_the_text_width(self):
        long = 'fifty lights in total split into twenty directional and twenty point and ten environment'
        md = ('Table: Wide.\n\n| Name | Type | Objects | Views per object | Lights | Format |\n'
              '|---|---|---|---|---|---|\n'
              f'| hdlong-complexv1 | Synthetic | 1198 | 3 | {long} | EXR |\n')
        tex = convert(md)
        spec = re.search(r'\\begin\{tabular\}\{(.*)\}\n\\toprule', tex).group(1)
        fracs = [float(f) for f in re.findall(r'p\{([\d.]+)\\linewidth\}', spec)]
        self.assertTrue(fracs, 'long column should become a paragraph column')
        # natural columns + paragraph columns + gaps fit in the line (natural ones estimated)
        self.assertLess(sum(fracs), 1.0)
        self.assertIn(r'\begin{tabular}[b]', tex)                # long header stacked
        self.assertFalse(md2tex.WARN)

    def test_impossible_table_warns(self):
        cells = ' | '.join(['supercalifragilistic'] * 10)
        convert('Table: Too wide.\n\n|' + '|'.join(f' C{i} ' for i in range(10)) + '|\n|'
                + '---|' * 10 + '\n| ' + cells + ' |\n')
        self.assertTrue(any('wider than the text' in w for w in md2tex.WARN))

    def test_alignment_markers_and_total_row(self):
        tex = convert('Table: T.\n\n| a | b | c |\n|:---|:---:|---:|\n| x | y | 1 |\n| **Total** | | **1** |\n')
        self.assertIn('{@{}lcr@{}}', tex)
        self.assertEqual(tex.count(r'\midrule'), 2)              # header rule + total rule
        tex = convert('Table: T.\n\n| a | b |\n|---|---|\n| x | 1 |\n| **B1** | **2** |\n')
        self.assertEqual(tex.count(r'\midrule'), 1)              # bold best value: no extra rule

    def test_table_without_caption_is_kept_visibly(self):
        tex = convert('Text.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n')
        self.assertIn('MISSING CAPTION', tex)
        self.assertTrue(md2tex.WARN)


class Trees(unittest.TestCase):
    def test_box_drawing_tree(self):
        md = ('```\nroot/\n└── <obj>@<mat>/              # one per object\n'
              '    ├── a_b.config               # params\n    └── cam_00001/\n        └── mask.exr\n```\n')
        tex = convert(md)
        self.assertIn(r'\begin{thesistree}', tex)
        self.assertIn(r'.1 {root/}. ', tex)
        self.assertIn(r'.2 {\DTnode{2}{<obj>@<mat>/}{one per object}}. ', tex)
        self.assertIn(r'.3 {\DTnode{3}{a\_b.config}{params}}. ', tex)
        self.assertIn(r'.4 {mask.exr}. ', tex)
        self.assertNotIn('verbatim', tex.lower())

    def test_indented_path_tree(self):
        tex = convert('```\nPolarPS/x/\n  y_1/\n    z#w/\n      light-01/S0.exr\n```\n')
        self.assertIn(r'.3 {z\#w/}. ', tex)
        self.assertIn(r'.4 {light-01/S0.exr}. ', tex)

    def test_code_block_and_long_line_warning(self):
        tex = convert('```\npython train.py --a ' + 'x' * 70 + '\n```\n')
        self.assertIn(r'\begin{Verbatim}', tex)
        self.assertTrue(any('72 characters' in w for w in md2tex.WARN))

    def test_unclosed_code_block_does_not_crash(self):
        convert('```\nopen block\n')
        self.assertTrue(any('never closed' in w for w in md2tex.WARN))


class Text(unittest.TestCase):
    def test_equation_stays_in_its_paragraph(self):
        tex = body(convert('the formula\n\n$$a = b$$\n\nwhere a is x.\n\nNew paragraph.\n'))
        self.assertRegex(tex, r'the formula\n\\begin\{equation\}')      # no blank line before
        self.assertRegex(tex, r'\\end\{equation\}\nwhere')               # continues the sentence
        tex = body(convert('the formula\n\n$$a = b$$\n\nThe next paragraph.\n'))
        self.assertRegex(tex, r'\\end\{equation\}\n\nThe next')          # new paragraph

    def test_short_caption_for_the_lists(self):
        tex = convert('[FIGURE: Figure/fig_x.pdf — One sentence here. A legend follows.]\n')
        self.assertIn(r'\caption[{One sentence here.}]{One sentence here. A legend follows.}', tex)
        tex = convert('[FIGURE: Figure/fig_x.pdf — Only one sentence, with e.g. a comma.]\n')
        self.assertIn(r'\caption{Only one sentence', tex)

    def test_placeholder_figure(self):
        tex = convert('[FIGURE: data flow of the model]\n')
        self.assertIn('FIGURE PLACEHOLDER', tex)
        self.assertNotIn(r'\caption', tex)
        self.assertNotIn(r'\begin{figure}', tex)   # hypcap: a figure float needs a caption

    def test_lists_quotes_comments_escaping(self):
        tex = body(convert('Intro:\n- first item\n- second `a_b` 50% & more\n\n1. one\n2. two\n'))
        self.assertIn(r'\begin{itemize}', tex)
        self.assertIn(r'\begin{enumerate}', tex)
        self.assertIn(r'\path{a_b} 50\% \& more', tex)
        tex = body(convert('He said "hello" <!-- lint-ok: E02 --> there.\n'))
        self.assertIn("``hello''", tex)
        self.assertNotIn('lint-ok', tex)

    def test_cross_references(self):
        floats = {('Figure', '4', 2): 'fig:other', ('Table', '3', 1): 'tab:mine'}
        tex = convert('See Figure 4.2, Table 3.1 and Figure 9.9.\n', floats=floats)
        self.assertIn(r'Figure~\ref{fig:other}', tex)
        self.assertIn(r'Table~\ref{tab:mine}', tex)
        self.assertIn('Figure 9.9', tex)
        self.assertTrue(any('Figure 9.9' in w for w in md2tex.WARN))


    def test_appendix_references_say_appendix(self):
        folder = os.path.join(HERE, '..', 'drafts')
        idx = md2tex.heading_index(folder)
        self.assertEqual(idx['Hyperparameters'], ('Appendix', 'app:hyperparameters-chap'))
        self.assertEqual(idx['Background and Literature Review'][0], 'Chapter')
        tex = convert('See [[Hyperparameters]].\n', headings=idx)
        self.assertIn(r'Appendix~\ref{app:hyperparameters-chap}', tex)


class Layout(unittest.TestCase):
    def test_two_sided_text_block_mirrors_by_physical_page(self):
        # FORMAT_RULES.md section 2: odd PDF pages are right-hand pages (inner 3.5 cm on the
        # left), even pages left-hand pages; the block is 15 cm wide on both
        odd, even = check_build.text_block(1), check_build.text_block(2)
        self.assertAlmostEqual(odd[0], 99.21, places=1)
        self.assertAlmostEqual(odd[1], 524.41, places=1)
        self.assertAlmostEqual(even[0], 70.87, places=1)
        self.assertAlmostEqual(even[1], 496.06, places=1)
        self.assertAlmostEqual(odd[1] - odd[0], 15 * check_build.PT_PER_CM, places=1)
        self.assertEqual(check_build.text_block(7), odd)
        self.assertEqual(check_build.text_block(10), even)


class Lint(unittest.TestCase):
    def lint(self, md, name='3_test.md', floats=None, headings=None):
        d = tempfile.mkdtemp()
        p = os.path.join(d, name)
        with open(p, 'w', encoding='utf-8') as fh:
            fh.write(md)
        problems = lint_drafts.Lint(p, floats or {}, headings or {}).run()
        return {code for _, code, _ in problems}, problems

    HEAD = '# Baseline and Experimental Framework\n\nOverview.\n\n## Section\n\n'

    def test_clean_draft(self):
        codes, problems = self.lint(self.HEAD + 'We used $K = 10$ images of 512 × 512 pixels, 2048 pixels '
                                    'and 34,921 objects.\n')
        self.assertEqual(codes, set(), problems)

    def test_symbols_sizes_numbers(self):
        codes, _ = self.lint(self.HEAD + 'Each object has K = 10 images.\n')
        self.assertIn('E02', codes)
        codes, _ = self.lint(self.HEAD + 'With $K$ lights we drew K images.\n')
        self.assertIn('E02', codes)
        codes, _ = self.lint(self.HEAD + "PolarPS's masks, i.e. the object's outline, and Model A.\n")
        self.assertNotIn('E02', codes)
        codes, _ = self.lint(self.HEAD + 'At level $i$ it does three things: (i) splits, (ii) filters and (iv) adds.\n')
        self.assertNotIn('E02', codes)
        codes, _ = self.lint(self.HEAD + 'At level $i$ it splits (i), and then i grows.\n')
        self.assertIn('E02', codes)
        codes, _ = self.lint(self.HEAD + 'Images of 512 x 512 pixels.\n')
        self.assertIn('E03', codes)
        codes, _ = self.lint(self.HEAD + 'We drew 2,048 pixels from 34921 objects.\n')
        self.assertEqual(sum(1 for c in codes if c == 'E04'), 1)

    def test_figures_tables_references(self):
        md = self.HEAD + 'Text without references.\n\n[FIGURE: Figure/does_not_exist.pdf — No full stop]\n'
        codes, _ = self.lint(md)
        self.assertTrue({'E05', 'E08'} <= codes)
        codes, _ = self.lint(self.HEAD + 'See Figures 3.1 and 3.2 and Section 3.1.\n')
        self.assertIn('E07', codes)
        codes, _ = self.lint(self.HEAD + '| a | b |\n|---|---|\n| 1 | 2 |\n')
        self.assertIn('E06', codes)
        codes, _ = self.lint(self.HEAD + 'As in [Nobody 2031].\n')
        self.assertIn('E07', codes)

    def test_unsupported_markdown_and_characters(self):
        codes, _ = self.lint(self.HEAD + '#### Too deep\n\nA ![img](a.png) and λ.\n')
        self.assertTrue({'E01', 'E11', 'E09'} <= codes)
        codes, _ = self.lint(self.HEAD + 'Unclosed $math and `code.\n')
        self.assertIn('E10', codes)
        codes, _ = self.lint(self.HEAD + '```\nopen\n')
        self.assertIn('E12', codes)

    def test_lint_ok_marker(self):
        codes, _ = self.lint(self.HEAD + 'The K = 10 run. <!-- lint-ok: E02 -->\n')
        self.assertNotIn('E02', codes)

    def test_lint_ok_marker_on_chapter_title(self):
        codes, _ = self.lint('# C: Carrier Tokens and Deformable Attention <!-- lint-ok: E02 -->\n\n'
                             'Overview.\n\n## Section\n\nText.\n')
        self.assertNotIn('E01', codes)
        self.assertNotIn('E02', codes)

    def test_table_labels_differ_between_chapters(self):
        lines = ['Table: Mean MAE on DiLiGenT over 10 objects and 10 trials of one run.']
        self.assertNotEqual(md2tex.float_labels(lines, '4')[1], md2tex.float_labels(lines, '6')[1])

    def test_current_drafts_pass(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()) as out:
            status = lint_drafts.main([])
        self.assertEqual(status, 0, 'a draft fails the lint:\n' + out.getvalue())


if __name__ == '__main__':
    unittest.main(verbosity=1 if '-q' in sys.argv else 2, argv=[sys.argv[0]])
