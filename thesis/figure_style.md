# Figure style

Every figure in the thesis, generated or adapted, follows the style of the SDM-UniPS paper
(Ikehata, CVPR 2023; `Desktop/thesis_documentation/references/SDM-UniPS.pdf`). Reference figures:
Fig. 2 (architecture diagram) and Figs. 5–6 (normal-map comparisons). Colours below were picked by
eye from the PDF render, so they are approximations of the paper's palette, not exact values.

## Common to all figures
- **Font:** sans-serif (Helvetica/Arial; in matplotlib `DejaVu Sans` is acceptable if Arial is
  missing), 7–8 pt at final printed size. Labels in sentence case, no bold except panel titles.
- **Size:** draw at the final width (full text width ≈ 15 cm with this template's margins; half
  width ≈ 7.3 cm) so text is not rescaled. Export as PDF (vector) for diagrams and plots, PNG at
  300 dpi for image grids.
- **Panels:** sub-figures labelled `(a) Title`, `(b) Title`, centred *below* each panel, as in
  SDM-UniPS Fig. 2. The thesis caption (`\caption`) goes below the figure.
- **No figure titles inside the image**: the caption carries the description.

## Architecture and data-flow diagrams (SDM-UniPS Fig. 2)
| Element | Style |
|---|---|
| Panel background | very light fill with no border: green `#EAF4E2` for the main pipeline, blue-grey `#E8EEF5` for a zoomed-in sub-module |
| Feature maps / tensors | solid green boxes `#70AD47`, white text inside (e.g. "Feature (R/4 × R/4)") |
| Tokens / per-pixel vectors | small squares; green `#70AD47` before aggregation, orange-yellow `#F4B183`/`#FFC000` after |
| Learned attention modules | white rounded rectangle, thin grey outline; the word "Transformer" in red `#C00000` beneath the module name |
| Module groups | dashed grey rectangle `#7F7F7F`, group name on top in grey |
| Arrows | thin dark grey `#595959`, small filled heads; dashed for "from other samples / images" |
| Operations (sum, concat) | circled symbol (⊕) in dark grey |
| Images | real thumbnails (input image, mask, normal map), not icons |
| Shapes / sizes | in parentheses under the label, e.g. `(G × G)`, `(R/4 × R/4)` |
| Modification points (thesis-specific) | circled numbers ①②③ in red `#C00000`, next to the changed component |

## Normal maps and error maps (SDM-UniPS Figs. 5–6)
- Normal maps encoded as RGB = (n + 1) / 2, background white or black consistently within a figure.
- Grid layout: rows = objects, columns = methods; method name and K under each column
  ("Ours (K=16)"), object name in white caps on the input image.
- Per-image MAE written in white inside the bottom of the image (`MAE=9.8°`).
- Error maps (if used): one sequential colormap for the whole thesis (`jet`-like is what the paper's
  appendix uses; prefer `viridis`/`magma` if a perceptual map is wanted), same colour range across
  the methods being compared, with a colour bar.

## Plots (curves, bars) — not present in the paper's main figures, so derived from its palette
- Background white, light grey major grid `#D9D9D9`, no top/right spines.
- Series colours, in this order: green `#70AD47`, orange `#ED7D31`, blue `#4472C4`, red `#C00000`,
  grey `#7F7F7F`. A given model keeps the same colour in every figure of the thesis
  (assign once in `thesis/figures_src/style.py` when the first plot is made).
- Error bars = ± paired SE where the text reports paired SE; state it in the caption.
- Axis labels with units (`MAE (°)`, `optimizer step`).

## Tables (for consistency with the paper; optional)
SDM-UniPS uses horizontal rules only (top, header, bottom; thin rules between groups), no vertical
lines, caption above the table, best value in bold.
