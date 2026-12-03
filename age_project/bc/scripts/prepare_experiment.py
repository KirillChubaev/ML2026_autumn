"""Freeze a stratified image split with conservative photo-similarity blocking.

Groups describe similar photographs, never inferred person identities.
Part A outputs remain unchanged. No model predictions are used here.
"""
import csv
import hashlib
import json
from datetime import datetime,timezone,timedelta
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

BC = Path(__file__).resolve().parents[1]
PROJECT = BC.parent


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def similarity(a, b):
    ac, bc = a-a.mean(), b-b.mean()
    ncc = float((ac*bc).sum() / max(float(np.linalg.norm(ac)*np.linalg.norm(bc)), 1e-8))
    mu_a, mu_b = uniform_filter(a, 7), uniform_filter(b, 7)
    va = uniform_filter(a*a, 7)-mu_a*mu_a
    vb = uniform_filter(b*b, 7)-mu_b*mu_b
    cov = uniform_filter(a*b, 7)-mu_a*mu_b
    c1, c2 = (0.01*255)**2, (0.03*255)**2
    m = ((2*mu_a*mu_b+c1)*(2*cov+c2))/((mu_a**2+mu_b**2+c1)*(va+vb+c2))
    return ncc, float(m[3:-3,3:-3].mean())


def main():
    out = BC / "data"
    out.mkdir(exist_ok=True)
    if (out/"manifest.csv").exists():
        raise ValueError("Experiment split is already frozen; do not overwrite")
    original = PROJECT / "results_final"
    rows = read_csv(original/"manifest.csv")
    parent = {r["path"]:r["path"] for r in rows}
    def find(path):
        while parent[path]!=path:
            parent[path]=parent[parent[path]]; path=parent[path]
        return path
    @lru_cache(maxsize=24000)
    def small(path):
        with Image.open(PROJECT/"data/raw/UTKFace"/path) as im:
            return np.asarray(im.convert("L").resize((64,64),Image.Resampling.BILINEAR),dtype=np.float64)
    scores=[]
    for pair in read_csv(original/"near_duplicate_candidates.csv"):
        ncc, ssim = similarity(small(pair["path_a"]),small(pair["path_b"]))
        blocked = ncc>=0.985 and ssim>=0.90
        scores.append(dict(path_a=pair["path_a"],path_b=pair["path_b"],ncc=ncc,ssim=ssim,blocked=blocked))
        if blocked: parent[find(pair["path_b"])]=find(pair["path_a"])
    groups=defaultdict(list)
    for r in rows:
        r["age"]=int(r["age"]);r["class_id"]=int(r["class_id"])
        groups[find(r["path"])].append(r)
    rng=np.random.default_rng(42)
    ratios=np.array([.7,.15,.15]); names=["train","val","test"]
    totals=np.bincount([r["class_id"] for r in rows],minlength=7)
    targets=[]
    for n in totals:
        desired=ratios*n;counts=np.floor(desired).astype(int)
        counts[np.argsort(-(desired-counts),kind="stable")[:n-counts.sum()]]+=1
        targets.append(counts)
    remaining=np.array(targets).T.copy()
    multi=[g for g in groups.values() if len(g)>1]
    rng.shuffle(multi);multi.sort(key=len,reverse=True)
    for members in multi:
        counts=np.bincount([r["class_id"] for r in members],minlength=7)
        allowed=np.array([bool((remaining[i]>=counts).all()) for i in range(3)])
        if not allowed.any(): raise ValueError("Photo group too large for exact class quotas")
        probability=ratios*allowed;probability/=probability.sum()
        part=int(rng.choice(3,p=probability));remaining[part]-=counts
        for r in members:r["split"]=names[part]
    single=[g[0] for g in groups.values() if len(g)==1]
    for c in range(7):
        members=[r for r in single if r["class_id"]==c];rng.shuffle(members)
        assert len(members)==int(remaining[:,c].sum())
        start=0
        for i,name in enumerate(names):
            n=int(remaining[i,c])
            for r in members[start:start+n]:r["split"]=name
            start+=n
    for members in groups.values():
        gid=hashlib.sha256("\n".join(sorted(r["path"] for r in members)).encode()).hexdigest()[:20]
        for r in members:r["photo_group"]="photo_"+gid
        assert len({r["split"] for r in members})==1
    rows.sort(key=lambda r:r["path"])
    fields=list(rows[0]);write_csv(out/"manifest.csv",rows,fields)
    for name in names:write_csv(out/f"{name}.csv",[r for r in rows if r["split"]==name],fields)
    write_csv(out/"photo_similarity_scores.csv",scores,["path_a","path_b","ncc","ssim","blocked"])
    split_by_path={r["path"]:r["split"] for r in rows}
    assert all(not r["blocked"] or split_by_path[r["path_a"]]==split_by_path[r["path_b"]] for r in scores)
    for key in ("path","sha256","pixel_sha256","photo_group"):
        sets=[{r[key] for r in rows if r["split"]==s} for s in names]
        assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    protocol={
        "date_moscow":datetime.now(timezone(timedelta(hours=3))).date().isoformat(), "seed":42,
        "source_manifest_sha256":hashlib.sha256((original/"manifest.csv").read_bytes()).hexdigest(),
        "experiment_manifest_sha256":hashlib.sha256((out/"manifest.csv").read_bytes()).hexdigest(),
        "images":len(rows),"split_counts":dict(Counter(r["split"] for r in rows)),
        "class_split_counts":{names[i]:targets and np.array(targets).T[i].tolist() for i in range(3)},
        "photo_rule":{"candidate_dhash_radius":4,"gray_size":64,"ncc_min":.985,"local_ssim_min":.90,"ssim_window":7},
        "photo_blocked_pairs":sum(r["blocked"] for r in scores),
        "photo_non_singleton_groups":len(multi),"largest_photo_group":max(map(len,groups.values())),
        "identity_ids_available":False,"person_disjointness_guaranteed":False,
        "selection_metric":"validation macro F1; validation cross entropy breaks ties",
        "test_policy":"No test inference until model selection is written to selected_model.json",
        "planned_models":["ResNet18 ImageNet1K V1 frozen backbone", "MobileNetV2 ImageNet1K V2 frozen backbone"],
        "head_variants":["linear unweighted", "linear weighted", "MLP weighted dropout"],
        "head_optimizer":"AdamW", "head_lr":.001,"head_batch_size":256,"head_epochs_max":40,"patience":8,
        "augmentation":"Optional training-only flipped image features for selected architecture; never val/test",
        "fine_tuning":"Optional last block fine-tuning if CPU benchmark makes it practical; selected by val only"
    }
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    print(json.dumps(protocol,indent=2),flush=True)


if __name__=="__main__":main()
