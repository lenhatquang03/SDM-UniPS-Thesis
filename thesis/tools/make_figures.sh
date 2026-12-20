#!/usr/bin/env bash
# Regenerate the thesis figures from thesis/figures_src/, check them, and install them in
# thesis/manuscript/Figure/. Figures are never copied in by hand (FORMAT_RULES.md, section 9).
#
#   thesis/tools/make_figures.sh              every job below
#   thesis/tools/make_figures.sh diagrams     only the named job(s)
#   thesis/tools/make_figures.sh -o diagrams  ... and open the preview folder on Windows
#
# After installing, every new figure is also rendered as a PNG preview in
# Desktop/thesis_documentation/figures/ (at 150 dpi, i.e. its printed size on screen).
#
# Each script draws at the final printed size and saves through style.save, which runs the
# layout check; a script exits 1 if any of its figures is not clean. Nothing is installed unless
# every selected script succeeds, and the installed files are then checked for size, resolution
# and fonts by check_build.py --figures.
#
# A new figure script is added to JOBS: name -> "script.py arguments" (the output folder is
# appended as the last argument).
set -euo pipefail

THESIS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$THESIS/figures_src"
DEST="$THESIS/manuscript/Figure"
PY="${THESIS_FIG_PY:-$HOME/.conda/envs/thesis-env/bin/python}"   # matplotlib + Arial (mscorefonts)
DATA="${THESIS_FIG_DATA:-$HOME/thesis_fig_data}"

declare -A JOBS=(
  [introduction]="ch1_introduction.py"   # overview of the models (Figure 1.1)
  [background]="ch2_background.py $DATA/diligent/DiLiGenT/pmsData"   # DiLiGenT images (Figure 2.1b)
  [datasets]="dataset_examples.py $DATA/samples $DATA/diligent/DiLiGenT/pmsData"
  [diagrams]="sdmunips_diagrams.py $DATA/samples"
  [wtconv]="ch4_wtconv.py $HOME/runs"          # DiLiGenT results of A, B1, B2 (tau 1, lam 1)
  [wess]="ch5_wess.py $DATA/wess $HOME/runs"   # npz from ch5_wess_data.py / ch5_wess_sites_data.py; DiLiGenT results
  [carrier]="ch6_carrier.py $DATA/wess $HOME/runs"   # Bear npz from ch5_wess_data.py (Figure 6.2a); DiLiGenT results (Figure 6.4)
  [decoupled]="ch7_decoupled.py $HOME/runs"   # diagrams; DiLiGenT results (Figure 7.3, v1 7.4)
  [discussion]="ch8_discussion.py $HOME/runs"   # synthetic and DiLiGenT results of all runs (Figure 8.1)
)

PREVIEW="${THESIS_PREVIEW_DIR:-/mnt/c/Users/Quang/Desktop/thesis_documentation}/figures"
OPEN=0
if [[ "${1:-}" == "-o" ]]; then OPEN=1; shift; fi
selected=("$@")
[[ ${#selected[@]} -eq 0 ]] && selected=("${!JOBS[@]}")

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/out" "$tmp/log"
status=0
for job in "${selected[@]}"; do
  [[ -n "${JOBS[$job]:-}" ]] || { echo "unknown job '$job' (known: ${!JOBS[*]})"; exit 2; }
  read -r script args <<< "${JOBS[$job]}"
  echo "== $job ($script)"
  rc=0
  # shellcheck disable=SC2086
  "$PY" "$SRC/$script" $args "$tmp/out" > "$tmp/log/$job.txt" 2>&1 || rc=$?
  grep -v '^wrote' "$tmp/log/$job.txt" || true
  if [[ $rc -ne 0 ]]; then echo "!! $job: exit status $rc (layout problems or a crash above)"; status=1; fi
done

if [[ $status -ne 0 ]]; then
  echo "make_figures: FAILED, no figure was installed"
  exit 1
fi
cp "$tmp/out"/* "$DEST"/
echo "== installed $(ls "$tmp/out" | wc -l) figure(s) in $DEST"
mkdir -p "$PREVIEW"
for f in "$tmp/out"/*; do
  b="$(basename "${f%.*}")"
  case "$f" in
    *.pdf) pdftoppm -r 150 -png -singlefile "$f" "$PREVIEW/$b" ;;
    *.png) cp "$f" "$PREVIEW/$b.png" ;;
  esac
done
echo "== previews: $PREVIEW"
[[ $OPEN -eq 1 ]] && explorer.exe "$(wslpath -w "$PREVIEW")" || true
python3 "$THESIS/tools/check_build.py" --figures
