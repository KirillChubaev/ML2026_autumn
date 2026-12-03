"""Apply an explicit, visually reviewed same-photograph pair table and resplit.

This is photo deduplication, not person recognition. Unreviewed similarity
scores never imply identity and never remove an image automatically.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from prepare_data import LABELS, plots, split_rows, write_csv


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--reviews",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        p.error("Output must be new or empty")
    a.output.mkdir(parents=True,exist_ok=True)
    s=json.loads((a.input/"summary.json").read_text(encoding="utf-8"))
    if s["identity_grouping"]:
        raise ValueError("This review stage is for the current ungrouped UTKFace run only")
    rows=read(a.input/"manifest.csv"); fields=list(rows[0]); bypath={r["path"]:r for r in rows}
    parent={path:path for path in bypath}
    def find(path):
        while parent[path]!=path:
            parent[path]=parent[parent[path]];path=parent[path]
        return path
    reviews=read(a.reviews)
    for pair in reviews:
        if pair["decision"]!="same_photograph_visually_confirmed":
            raise ValueError("Only explicit confirmed photo-copy decisions accepted")
        x,y=pair["path_a"],pair["path_b"]
        if x not in bypath or y not in bypath: raise ValueError("Review references an unknown retained path")
        parent[find(y)]=find(x)
    groups=defaultdict(list)
    for row in rows:
        row["age"]=int(row["age"]);row["class_id"]=int(row["class_id"])
        groups[find(row["path"])].append(row)
    kept=[];excluded=[]; conflict_files=0; copy_files=0
    for members in groups.values():
        members.sort(key=lambda r:r["path"])
        if len({r["age"] for r in members})>1:
            excluded.extend(dict(r,reason="reviewed_same_photo_conflicting_ages") for r in members)
            conflict_files+=len(members)
        else:
            kept.append(members[0])
            excluded.extend(dict(r,reason="reviewed_photo_copy",kept_path=members[0]["path"]) for r in members[1:])
            copy_files+=len(members)-1
    kept.sort(key=lambda r:r["path"])
    split_rows(kept,s["config"]["seed"])
    for row in kept:
        if row["prepared_path"]:
            old=a.input/row["prepared_path"]
            rel=Path("images")/row["split"]/f"{row['class_id']:02d}"/(row["pixel_sha256"]+".png")
            dest=a.output/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            try: os.link(old,dest)
            except OSError: shutil.copy2(old,dest)
            row["prepared_path"]=rel.as_posix()
    # Every explicitly reviewed photo component has at most one survivor.
    assert all(sum(r["path"] in {m["path"] for m in members} for r in kept)<=1
               for members in groups.values() if len(members)>1)
    for filename in ("audit.csv","issues.csv","exact_duplicates_removed.csv","conflicts_excluded.csv"):
        shutil.copy2(a.input/filename,a.output/filename)
    shutil.copy2(a.reviews,a.output/"review_decisions.csv")
    write_csv(a.output/"review_exclusions.csv",excluded,fields+["reason","kept_path"])
    write_csv(a.output/"manifest.csv",kept,fields)
    for split in ("train","val","test"):
        write_csv(a.output/f"{split}.csv",[r for r in kept if r["split"]==split],fields)
    current={r["path"]:r for r in kept}
    near=[]
    for pair in read(a.input/"near_duplicate_candidates.csv"):
        if pair["path_a"] in current and pair["path_b"] in current:
            pair["split_a"]=current[pair["path_a"]]["split"]
            pair["split_b"]=current[pair["path_b"]]["split"]
            pair["cross_split"]=pair["split_a"]!=pair["split_b"]
            near.append(pair)
    write_csv(a.output/"near_duplicate_candidates.csv",near,
              ["path_a","path_b","hamming","split_a","split_b","cross_split"])
    audit=read(a.output/"audit.csv")
    for row in audit:
        for key in ("age","class_id"):
            if row.get(key): row[key]=int(row[key])
            else: row.pop(key,None)
        for key in ("laplacian_variance","gray_mean"):
            if row.get(key): row[key]=float(row[key])
            else: row.pop(key,None)
    plots(audit,kept,a.output)
    category=[dict(class_id=c,category=LABELS[c],
                   before_cleaning=s["category_counts"][c]["before_cleaning"],
                   retained=sum(r["class_id"]==c for r in kept),
                   **{sp:sum(r["class_id"]==c and r["split"]==sp for r in kept) for sp in ("train","val","test")})
              for c in range(7)]
    write_csv(a.output/"category_counts.csv",category)
    s.update(retained_images=len(kept),category_counts=category,
             split_counts=dict(Counter(r["split"] for r in kept)),
             imbalance_max_min=max(r["retained"] for r in category)/min(r["retained"] for r in category),
             near_candidate_pairs_before_review=s["near_candidate_pairs"],
             near_candidate_pairs=len(near),
             near_candidate_pairs_cross_split=sum(r["cross_split"] for r in near),
             review_confirmed_photo_pairs=len(reviews),
             review_photo_groups=sum(len(g)>1 for g in groups.values()),
             review_excluded_files=len(excluded),review_conflict_files=conflict_files,
             review_same_age_copies_removed=copy_files,
             review_decisions_sha256=hashlib.sha256(a.reviews.read_bytes()).hexdigest(),
             manifest_sha256=hashlib.sha256((a.output/"manifest.csv").read_bytes()).hexdigest())
    s["checks"]["images_accounted_for"]=(s["image_files"]==s["excluded_issue_files"]+s["duplicates_removed"]+
                  s["conflicting_age_files_excluded"]+s["review_excluded_files"]+len(kept))
    s["checks"]["reviewed_photo_copies_removed"]=True
    ntrain=s["split_counts"]["train"]
    s["class_weights_train"]=[ntrain/(7*r["train"]) for r in category]
    (a.output/"summary.json").write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:s[k] for k in ("retained_images","review_confirmed_photo_pairs","review_excluded_files", "review_conflict_files", "review_same_age_copies_removed","split_counts")},indent=2))


if __name__=="__main__": main()
