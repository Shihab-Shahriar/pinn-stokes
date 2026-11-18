#!/usr/bin/env bash
# Render equation PNGs and collect old/new paper figures into assets/.
# Usage: bash render_assets.sh [build_dir]   (build_dir holds LaTeX aux files; default: mktemp under $TMPDIR or ./build)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
paper="${NEMO_PAPER:-$HOME/nemo}"
build="${1:-$here/build}"
mkdir -p "$build" "$here/assets"

# Equations: pdflatex (standalone) -> transparent PNG at 400 dpi
for tex in "$here"/eqs/eq*.tex "$here"/eqs/sym_*.tex; do
  name="$(basename "$tex" .tex)"
  (cd "$here/eqs" && pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$build" "$name.tex" >/dev/null)
  dpi=400; [[ "$name" == sym_* ]] && dpi=1000
  pdftocairo -png -transp -r "$dpi" -singlefile "$build/$name.pdf" "$here/assets/$name"
done

# Published ("old") figures from the paper repo
pdftoppm -png -r 500 -singlefile "$paper/figs/nbody_correction_effect.pdf" "$here/assets/old_fig2"
pdftoppm -png -r 250 -singlefile "$paper/figs/grand_M_acc_uniform_fixed_N_P200.pdf" "$here/assets/old_fig3"
git -C "$paper" show HEAD:figs/helens_3body_comparison_nbody.pdf > "$build/old_fig7.pdf"
pdftoppm -png -r 250 -singlefile "$build/old_fig7.pdf" "$here/assets/old_fig7"

# Current figures from this repo
for f in fig2_nbody_acc_bars fig3_phi_acc fig7_helen_3body fig_ring_sed_P5_S0.5; do
  cp "$repo/figures/$f.png" "$here/assets/$f.png"
done
echo "assets written to $here/assets"
