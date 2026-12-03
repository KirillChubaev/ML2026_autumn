"""Create reproducible example sheets after prepare_data.py."""
import argparse
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from prepare_data import LABELS, rgb_image


def font(size):
    for candidate in ("C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try: return ImageFont.truetype(candidate, size)
        except OSError: pass
    return ImageFont.load_default()


def sheet(items, root, output, columns, tile=200, title_height=55):
    rows = (len(items)+columns-1)//columns
    canvas = Image.new("RGB", (columns*tile, rows*(tile+title_height)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (path, label) in enumerate(items):
        x, y = (i%columns)*tile, (i//columns)*(tile+title_height)
        im = rgb_image(root/path).resize((tile-12,tile-12), Image.Resampling.BILINEAR)
        canvas.paste(im, (x+6, y+6))
        draw.multiline_text((x+8,y+tile), label, font=font(17), fill="black", spacing=2)
    canvas.save(output)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--results", required=True, type=Path)
    a = p.parse_args()
    with (a.results/"manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        records = list(csv.DictReader(f))
    rng = np.random.default_rng(42)
    selected = []
    for c in range(7):
        members = [r for r in records if int(r["class_id"])==c]
        selected.append([members[int(i)] for i in rng.choice(len(members),2,replace=False)])
    items = [(selected[c][j]["path"], f"{LABELS[c]} лет\nметка {selected[c][j]['age']}") for j in range(2) for c in range(7)]
    sheet(items,a.raw,a.results/"face_examples.png",7)
    with (a.results/"audit.csv").open(encoding="utf-8-sig",newline="") as f:
        audit = [r for r in csv.DictReader(f) if r.get("laplacian_variance")]
    low = sorted(audit,key=lambda r:float(r["laplacian_variance"]))[:6]
    sheet([(r["path"],f"Laplacian {float(r['laplacian_variance']):.1f}\nметка {r.get('age','?')}") for r in low], a.raw,a.results/"quality_examples.png",6)
    with (a.results/"near_duplicate_candidates.csv").open(encoding="utf-8-sig",newline="") as f:
        near = sorted(csv.DictReader(f),key=lambda r:(int(r["hamming"]),r["path_a"],r["path_b"]))[:3]
    if near:
        sheet([(r[k],f"Пара {i+1}, d={r['hamming']}\n{r['split_a'] if k=='path_a' else r['split_b']}") for i,r in enumerate(near) for k in ("path_a","path_b")],
              a.raw,a.results/"near_examples.png",6)
    with (a.results/"example_files.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f); w.writerow(["path","caption"]); w.writerows(items)
    print("Example sheets created")


if __name__ == "__main__":
    main()
