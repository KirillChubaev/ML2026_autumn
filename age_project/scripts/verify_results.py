"""Validate empirical preparation outputs without training a model."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import numpy as np
from data_loader import AgeDataset


def main():
    p=argparse.ArgumentParser(); p.add_argument("--results",required=True,type=Path); a=p.parse_args()
    d=a.results
    s=json.loads((d/"summary.json").read_text(encoding="utf-8"))
    with (d/"manifest.csv").open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    assert len(rows)==s["retained_images"]
    assert hashlib.sha256((d/"manifest.csv").read_bytes()).hexdigest()==s["manifest_sha256"]
    assert len({r["path"] for r in rows})==len(rows)
    for k in ("path","sha256","pixel_sha256"):
        parts=[{r[k] for r in rows if r["split"]==split} for split in ("train","val","test")]
        assert not(parts[0]&parts[1] or parts[0]&parts[2] or parts[1]&parts[2])
    if not s["identity_grouping"]:
        for c in s["category_counts"]:
            for split,ratio in (("train",.7),("val",.15),("test",.15)):
                assert abs(c[split]-c["retained"]*ratio)<1.001
    def check(row):
        path=d/row["prepared_path"]
        with Image.open(path) as im:
            assert im.size==(s["config"]["size"],)*2 and im.mode=="RGB" and im.format=="PNG"
            im.load()
        return hashlib.sha256(path.read_bytes()).hexdigest()
    with ThreadPoolExecutor(max_workers=8) as pool: hashes=list(pool.map(check,rows))
    # An unexpected collision after resizing must not silently cross splits.
    memberships={}
    for r,h in zip(rows,hashes):
        assert h not in memberships or memberships[h]==r["split"]
        memberships[h]=r["split"]
    batches={}
    for split in ("train","val","test"):
        ds=AgeDataset(d/"manifest.csv",d,split,size=s["config"]["size"])
        x,y=next(ds.batches(32))
        assert x.shape==(32,3,s["config"]["size"],s["config"]["size"]) and x.dtype==np.float32 and y.dtype==np.int64 and np.isfinite(x).all()
        batches[split]={"count":len(ds),"batch_shape":list(x.shape),"dtype":str(x.dtype)}
    report={"passed":True,"prepared_images_decoded":len(rows),"cross_split_original_hashes":0,
            "cross_split_prepared_hashes":0,"stratification_rounding_checked":not s["identity_grouping"],
            "batches":batches,"synthetic_test_note":"Run verify_pipeline.py separately; synthetic checks are not UTKFace statistics."}
    (d/"validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
