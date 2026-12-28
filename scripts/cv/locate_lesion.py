"""Where is the lesion in one ultrasound image? The app's answer, on the command line.

    python scripts/cv/locate_lesion.py image.png
    python scripts/cv/locate_lesion.py image.png --save boxed.png
    python scripts/cv/locate_lesion.py image.png --box 120 80 260 210    # the doctor's own box

Prints JSON: status, source (the doctor, the measuring marks, or three models that agree), the box and whether the
app may show it (docs/cv/lesion_location.md). ``--save`` draws the box: green when the app may show it, orange when
not. Research prototype, not for clinical use. Needs the ``cv`` extra.
"""

import argparse
import json
from pathlib import Path

from PIL import ImageDraw

from liversira_ai.cv.data.preprocessing import load_rgb
from liversira_ai.cv.lesion_location import MODEL_DIR, Locator


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="the doctor's box, in pixels")
    parser.add_argument("--save", type=Path, help="where to save the image with the box drawn on it (PNG)")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    if not args.image.is_file():
        raise SystemExit(f"no such image: {args.image}")

    answer = Locator.load(args.model_dir).locate(args.image, doctor_box=args.box)
    if args.save and answer["box"]:
        image = load_rgb(args.image)
        ImageDraw.Draw(image).rectangle(answer["box"], outline=(0, 200, 0) if answer["show_to_user"] else (255, 140, 0), width=3)
        image.save(args.save)
    print(json.dumps(answer, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
