"""Score dHash candidates and render selected photo pairs for visual review.

Produces candidates only. Never creates a confirmed decision automatically.
The supplied photo_copy_review.csv records the separate visual comparison.
"""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from make_examples import sheet
from prepare_data import write_csv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--max-mae",type=float,default=3)
    p.add_argument("--max-p99",type=float,default=15)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    @lru_cache(maxsize=24000)
    def small(path):
        with Image.open(a.raw/path) as im:
            return np.asarray(im.convert("RGB").resize((64,64),Image.Resampling.BILINEAR),dtype=np.int16)
    with (a.results/"near_duplicate_candidates.csv").open(encoding="utf-8-sig",newline="") as f:
        pairs=list(csv.DictReader(f))
    chosen=[]
    for pair in pairs:
        diff=np.abs(small(pair["path_a"])-small(pair["path_b"]))
        pair["mae"]=float(diff.mean());pair["p99"]=float(np.quantile(diff,.99))
        if pair["mae"]<=a.max_mae and pair["p99"]<=a.max_p99:
            chosen.append(pair)
    write_csv(a.output/"all_scores.csv",pairs)
    write_csv(a.output/"candidates_for_review.csv",chosen)
    for start in range(0,len(chosen),12):
        items=[]
        for i,pair in enumerate(chosen[start:start+12],start+1):
            for key in ("path_a","path_b"):
                items.append((pair[key],f"{i}: MAE {pair['mae']:.1f}\nage {pair[key].split('_')[0]}"))
        sheet(items,a.raw,a.output/f"review_{start//12+1:02d}.png",6,tile=160,title_height=42)
    print(f"Selected {len(chosen)} of {len(pairs)} pairs for visual review; no decisions inferred")


if __name__=="__main__": main()
