"""Composite a transparent Blender render onto white for viewing: python3 flatten_on_white.py in.png out.png"""
import sys
from PIL import Image
im = Image.open(sys.argv[1]).convert("RGBA")
bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
bg.convert("RGB").save(sys.argv[2])
