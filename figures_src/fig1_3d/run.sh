#!/usr/bin/env bash
# usage: ./run.sh preview|final
cd "$(dirname "$0")"; S=~/.claude/skills/research-image-blender/scripts
export BKIT=$PWD/kit; unset OCIO
~/Downloads/blender-5.1.2-linux-x64/blender -b -P scene.py -- out $1 2>&1 | grep -E "Traceback|Error|File \"|FRAMING|RENDER_DONE|line [0-9]"
python3 $S/flatten_on_white.py out/render_$1.png out/white_$1.png
