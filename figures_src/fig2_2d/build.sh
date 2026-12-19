#!/usr/bin/env bash
# Rebuild Fig. 2 (SVG generated in Python, exported by Inkscape with text converted to paths).
cd "$(dirname "$0")"
python3 make_fig2.py fig2.svg
inkscape fig2.svg --export-type=pdf --export-text-to-path -o ../../paper/figures/fig2_architecture.pdf
cp fig2.svg ../../paper/figures/fig2_architecture.svg
