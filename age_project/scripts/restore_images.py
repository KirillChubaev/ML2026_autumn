"""Restore prepared PNGs using the frozen manifest, without changing its split."""
import argparse,csv,hashlib
from pathlib import Path
from PIL import Image,ImageOps

def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=root/"data/raw/UTKFace")
    p.add_argument("--output",type=Path,default=root/"results_final")
    p.add_argument("--limit",type=int,help="Restore only first N rows for a smoke check")
    a=p.parse_args()
    if not a.raw.is_dir():p.error("First download UTKFace using scripts/download_data.py")
    with (root/"results_final/manifest.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    restored=0
    for r in rows[:a.limit]:
        source=(a.raw/r["path"]).resolve();target=(a.output/r["prepared_path"]).resolve()
        if not source.is_relative_to(a.raw.resolve()) or not target.is_relative_to(a.output.resolve()):raise ValueError("Invalid manifest path")
        if target.exists():
            with Image.open(target) as im:im.load();assert im.mode=="RGB" and im.size==(224,224)
            continue
        if hashlib.sha256(source.read_bytes()).hexdigest()!=r["sha256"]:raise ValueError(f"Source checksum mismatch: {r['path']}")
        with Image.open(source) as im:rgb=ImageOps.exif_transpose(im).convert("RGB").resize((224,224),Image.Resampling.BILINEAR)
        target.parent.mkdir(parents=True,exist_ok=True);rgb.save(target);restored+=1
        if restored%1000==0:print(f"Restored {restored} images",flush=True)
    print(f"Restored {restored}; manifests and split unchanged.")

if __name__=="__main__":main()
