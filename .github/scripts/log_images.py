"""Prints the check screenshots into the job log (small JPEGs, base64), between marker lines,
so they can be looked at from the log alone. Usage: python log_images.py DIR"""
import base64
import io
import pathlib
import sys

from PIL import Image

for path in sorted(pathlib.Path(sys.argv[1]).glob("*.png")):
    image = Image.open(path).convert("RGB")
    image.thumbnail((720, 1600))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=70)
    print(f"IMAGE-START {path.name}")
    print(base64.b64encode(buffer.getvalue()).decode())
    print(f"IMAGE-END {path.name}")
