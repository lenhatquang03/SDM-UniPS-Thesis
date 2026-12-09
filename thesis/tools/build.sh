#!/usr/bin/env bash
# Build the thesis PDF from the Markdown drafts, enforcing thesis/FORMAT_RULES.md.
#
#   thesis/tools/build.sh          check, convert every draft that has text, build, check again
#   thesis/tools/build.sh 3        same, then also cut out Chapter 3 as its own PDF
#   thesis/tools/build.sh A        ... appendix A (A-D)
#   thesis/tools/build.sh -f 3     build even if the drafts fail the lint (work-in-progress preview)
#   thesis/tools/build.sh -o 3     ... and open the chapter preview and its page sheet on Windows
#
# Steps, in order; the first two stop the build when they fail:
#   1. tools/test_format_tools.py  the converter and the linter still do what the rules say
#   2. tools/lint_drafts.py        the drafts follow the rules (skipped as a gate with -f)
#   3. tools/md2tex.py             drafts -> manuscript/Chapter/*.tex
#   4. latexmk                     manuscript/main.tex -> build/main.pdf
#   5. tools/check_build.py        log, PDF (margins, fonts, page size) and figures
# The preview is copied even when step 5 finds problems, but the script then exits with status 1.
# With a chapter, tools/conversion_report.py then writes chapter_<N>_report.md (status, sections,
# figures, tables, open NOTEs and warnings) and chapter_<N>_pages.png (all pages as thumbnails).
#
# Outputs: thesis/manuscript/build/main.pdf, copied to the Desktop preview folder as
# thesis_preview.pdf (and chapter_<N>_preview.pdf when a chapter is given).
# Drafts with nothing but headings and NOTEs are skipped, so their .tex stubs are kept.
# Figures are not built here: thesis/tools/make_figures.sh regenerates and checks them.
set -euo pipefail

FORCE=0; OPEN=0
while [[ "${1:-}" == -* ]]; do
  case "$1" in
    -f) FORCE=1 ;;
    -o) OPEN=1 ;;
    *) echo "unknown option $1 (use -f, -o)"; exit 2 ;;
  esac
  shift
done

THESIS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRAFTS="$THESIS/drafts"
MS="$THESIS/manuscript"
PREVIEW="${THESIS_PREVIEW_DIR:-/mnt/c/Users/Quang/Desktop/thesis_documentation}"
PY="${THESIS_PY:-python3}"

declare -A MAP=(
  [acknowledgement.md]=0_2_Acknowledgment.tex
  [abstract.md]=0_3_Abstract.tex
  [1_introduction.md]=1_Introduction.tex
  [2_background_literature_review.md]=2_Background_Literature_Review.tex
  [3_baseline_framework.md]=3_Baseline_Framework.tex
  [4_b1_wtconv.md]=4_B1_WTConv.tex
  [5_b2_wess.md]=5_B2_WESS.tex
  [6_c_carrier_dat.md]=6_C_Carrier_DAT.tex
  [7_decoupled_decoder.md]=7_Decoupled_Decoder.tex
  [8_discussion.md]=8_Discussion.tex
  [9_conclusions.md]=9_Conclusions.tex
  [appendix_a_hyperparameters.md]=Appendix_A_Hyperparameters.tex
  [appendix_b_per_object.md]=Appendix_B_PerObject.tex
  [appendix_c_derivations.md]=Appendix_C_Derivations.tex
  [appendix_d_dead_branch.md]=Appendix_D_DeadBranch.tex
)

has_text() {  # any line that is not a heading, a NOTE, or blank
  grep -qvE '^(#|>|[[:space:]]*$)' "$1"
}

echo "== testing the format tools"
TESTLOG="$(mktemp)"; trap 'rm -f "$TESTLOG"' EXIT
"$PY" "$THESIS/tools/test_format_tools.py" -q > "$TESTLOG" 2>&1 || {
  cat "$TESTLOG"; echo "format tools are broken: fix md2tex.py / lint_drafts.py first"; exit 1; }
tail -1 "$TESTLOG"

echo "== checking the drafts (tools/lint_drafts.py)"
if ! "$PY" "$THESIS/tools/lint_drafts.py"; then
  if [[ $FORCE -eq 1 ]]; then echo "!! lint errors ignored (-f): this preview is not in format"
  else echo "fix the errors above (FORMAT_RULES.md), or build a preview anyway with: build.sh -f ${1:-}"; exit 1; fi
fi

echo "== converting drafts"
for md in "${!MAP[@]}"; do
  src="$DRAFTS/$md"
  [[ -f "$src" ]] || continue
  if has_text "$src"; then
    "$PY" "$THESIS/tools/md2tex.py" "$src" "$MS/Chapter/${MAP[$md]}"
  fi
done

echo "== building"
cd "$MS"
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > build/latexmk_out.txt 2>&1 || {
  echo "LaTeX failed; last errors:"; grep -n -A3 '^!' build/main.log | head -30; exit 1; }
echo "== checking the build (tools/check_build.py)"
CHECK=0
"$PY" "$THESIS/tools/check_build.py" || CHECK=1

mkdir -p "$PREVIEW"
cp build/main.pdf "$PREVIEW/thesis_preview.pdf"
echo "== thesis: $PREVIEW/thesis_preview.pdf"

if [[ $# -ge 1 ]]; then
  # find the page range of the requested chapter from the running headers
  case "$1" in
    [1-9]) start_pat="^CHAPTER $1\\." ;;
    [A-Da-d]) start_pat="^APPENDIX ${1^^}\\." ;;
    *) echo "unknown chapter '$1'"; exit 1 ;;
  esac
  n=$(pdfinfo build/main.pdf | awk '/^Pages:/{print $2}')
  first=""; last=""
  for ((p=1; p<=n; p++)); do
    # only the first non-empty line: the running head, or the title on a chapter's opening page
    # (an appendix opens with "D. TITLE", without the word APPENDIX; sed adds it;
    # a whole-page search also matches the "CHAPTER N." entries of the table of contents)
    head=$(pdftotext -f $p -l $p -layout build/main.pdf - | grep -m1 -v '^\s*$' | sed -E 's/^ *//; s/^([A-D]\. [A-Z]{3})/APPENDIX \1/' \
           | grep -E '^(CHAPTER|APPENDIX) [0-9A-D]+\.' || true)
    if [[ -n "$head" ]]; then
      if [[ "$head" =~ $start_pat ]]; then [[ -z "$first" ]] && first=$p; last=$p
      elif [[ -n "$first" ]]; then break; fi
    elif [[ -n "$first" ]]; then last=$p; fi
  done
  if [[ -z "$first" ]]; then echo "chapter $1 not found in the PDF"; exit 1; fi
  out="$PREVIEW/chapter_${1}_preview.pdf"
  pages=()
  tmp=$(mktemp -d)
  for ((p=first; p<=last; p++)); do pdfseparate -f $p -l $p build/main.pdf "$tmp/p-$p.pdf" 2>/dev/null; pages+=("$tmp/p-$p.pdf"); done
  # pdfunite needs at least two inputs; a one-page chapter is copied as it is
  if (( ${#pages[@]} == 1 )); then cp "${pages[0]}" "$out"; else pdfunite "${pages[@]}" "$out" 2>/dev/null; fi
  rm -rf "$tmp"
  echo "== chapter $1 (PDF pages $first-$last): $out"
  echo "== conversion report"
  REPORT_ARGS=("$1"); [[ $OPEN -eq 1 ]] && REPORT_ARGS+=(--open)
  "$PY" "$THESIS/tools/conversion_report.py" "${REPORT_ARGS[@]}" > /dev/null || true
  echo "== report: $PREVIEW/chapter_${1}_report.md"
  echo "== page sheet: $PREVIEW/chapter_${1}_pages.png"
fi

if [[ $CHECK -ne 0 ]]; then
  echo "BUILD NOT IN FORMAT: see the check_build.py errors above (preview copied anyway)"
  exit 1
fi
