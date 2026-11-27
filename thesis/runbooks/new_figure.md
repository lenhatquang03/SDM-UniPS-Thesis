# Runbook: make a new figure

Use this when the author asks for a figure, for example: *"Make a diagram of the WTConv block for
Chapter 4; follow `thesis/runbooks/new_figure.md`"*. It covers diagrams, plots and image grids.
Follow the steps in order; do not skip step 5 (looking at the figure).

All commands run from the repository root (`~/SDM-UniPS-thesis`). Figure scripts need the thesis
environment: `$HOME/.conda/envs/thesis-env/bin/python` (matplotlib with Arial). Data samples are in
`$HOME/thesis_fig_data/`.

## Ground rules

1. **Every figure comes from a script** in `thesis/figures_src/`, built on `diagram.py` (shapes)
   and `style.py` (fonts, sizes, colours, layout check). No hand-made images, no screenshots of
   papers: a figure from a paper is redrawn and credited in its caption ("adapted from [Author
   Year]").
2. **No styling in the script.** No `fontsize=`, colour codes, font names or `fig.savefig`. Sizes
   and colours come from `style.py` / `diagram.py`; saving is `style.save(fig, path)`; the script
   ends with `sys.exit(style.finish())`.
3. **Drawn at the printed size**: 15 cm wide (full text width) or 7.3 cm (half). Never scaled in
   LaTeX.
4. **Installed only by `tools/make_figures.sh`**, never copied into `manuscript/Figure/` by hand.
5. Numbers in a plot come from the run logs or results files; write their source in a comment.
   Never invent data.

## Step 1: read

- `thesis/FORMAT_RULES.md`, section 9 (all of it): sizes, palette, how each element is drawn.
- `thesis/figures_src/figure_template.py`: the structure every script follows (a diagram and a
  plot).
- For a diagram: the functions in `thesis/figures_src/diagram.py` and one existing diagram in
  `thesis/figures_src/sdmunips_diagrams.py` that resembles what is asked. For an image grid:
  `grid()` in `thesis/figures_src/dataset_examples.py`.

## Step 2: decide the form

| Kind | Format | Canvas | Look at |
|---|---|---|---|
| Architecture / data-flow diagram | PDF | `canvas(15.0, h)` (cm) | `sdmunips_diagrams.py` |
| Plot (curves, bars) | PDF | `plt.subplots(figsize=(style.FULL_W or style.HALF_W, h))` | `fig_template_plot` |
| Image grid (renders, normal maps) | PNG, 300 dpi | `dataset_examples.grid(...)` | `dataset_examples.py` |

File name `fig_<topic>.pdf` (or `.png`): the label becomes `fig:<topic>`, so keep it unique.
Diagram background: green `GREEN_BG` for a main pipeline, blue `BLUE_BG` for a zoomed-in part.
Modification points: red markers, `marker(...)` above the top-right corner of the changed box (or
`group(..., n=...)`). Plots: model colours in `style.SERIES` order; when the first results plot is
made, fix each model's colour once in `style.MODEL_COLORS` and use it everywhere after.

## Step 3: write the script

- Figures for one chapter go in one script, e.g. `figures_src/ch4_wtconv.py`; start it by copying
  `figure_template.py`. Add to an existing script instead when the topic is the same.
- Size every box from its text before placing it:
  `style.text_size('Light axis\n×1')` → (width, height) in cm. A box needs at least the text
  width + 0.15 cm and the text height + 0.07 cm (names are 7.5 pt, labels 7 pt).
- Shapes under a box go `label(ax, x, y - 0.1, '(K, 256, 128, 128)')`; if there is no room
  below, above with `va='bottom'`. Leave about 0.3 cm between boxes for arrows.

## Step 4: register and generate

Add a job to `JOBS` in `thesis/tools/make_figures.sh`:

```
[wtconv]="ch4_wtconv.py $DATA/samples"        # name -> script and its arguments (output dir is appended)
```

Then:

```
bash thesis/tools/make_figures.sh -o wtconv
```

Every figure must print `[layout] <file>: clean` and the run must end with
`[check] figures: 0 error(s)`; otherwise nothing is installed. Fix a layout problem by moving or
resizing boxes and labels (measure with `style.text_size`), never by making text smaller than the
`style.py` sizes or by turning the check off. The message names the text and what it touches:

| Message | Meaning |
|---|---|
| `crosses a ... edge` | the text does not fit inside its box (2 pt left/right, 1 pt top/bottom): widen or heighten the box |
| `is closer than 1.0 pt to a ...` | a text outside a box nearly touches it: move it away |
| `is crossed by an arrow or line` | an arrow or line passes through or within 0.5 pt of the text: reroute or move the text |
| `overlaps text ...` | two texts overlap |
| `leaves the figure` | the text runs past the canvas: move it in, or enlarge the canvas height |

## Step 5: look at it

The preview is in `Desktop/thesis_documentation/figures/<file>.png` (on this machine
`/mnt/c/Users/Quang/Desktop/thesis_documentation/figures/`); read it with the Read tool. Check
what the layout check cannot: the reading order is left to right or top to bottom, every arrow
starts and ends on the box it connects, nothing is cramped, and it looks like the existing
figures (compare with `fig_sdmunips_overview.png` or `fig_sdmunips_decoder.png` in the same
folder). Fix and regenerate until it is right.

## Step 6: use it in the draft

- Put `[FIGURE: Figure/fig_<topic>.pdf — Caption.]` on its own line where the figure belongs in
  the draft. The caption is one descriptive sentence ending in a full stop (a short legend may
  follow); it says "adapted from [Author Year]" if redrawn from a paper.
- The text must refer to it as `Figure <chapter>.<n>` (the lint checks this, E08). If the draft
  is frozen (already checked by the author), ask before adding a sentence.
- Build: `bash thesis/tools/build.sh -o <chapter>`. It must exit 0. The chapter preview and its
  page sheet open on the author's screen.

## Step 7: hand over

Reply in this form:

```
Figure: fig_<topic>.pdf   (script figures_src/<script>.py, job <job>)
Layout check: clean        Build: IN FORMAT
Preview: C:\Users\Quang\Desktop\thesis_documentation\figures\fig_<topic>.png
Used in: drafts/<file>.md line <n>, as Figure <chapter>.<n>   (or: not placed yet)
Needs your decision: <anything left open>   (or: nothing)
```
