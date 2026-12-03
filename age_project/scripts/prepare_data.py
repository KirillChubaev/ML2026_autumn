"""Audit UTKFace and create deterministic, stratified manifests and RGB PNGs.

No identity is inferred from filenames, timestamps, or face similarity.
Only a supplied, reliable person_id table enables identity grouping.
"""
import argparse
import csv
import hashlib
import json
import platform
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PIL
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = False
LABELS = ["0–12", "13–17", "18–30", "31–44", "45–54", "55–64", "65+"]
BOUNDARIES = (12, 17, 30, 44, 54, 64, 116)
PATTERN = re.compile(r"^(\d+)_([01])_([0-4])_(\d{17})(?:\.jpg\.chip)?\.(?:jpg|jpeg|png)$", re.I)


def age_class(age):
    if not 0 <= age <= 116:
        raise ValueError(f"Age outside documented range: {age}")
    return next(i for i, upper in enumerate(BOUNDARIES) if age <= upper)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else ["path", "reason"])
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def rgb_image(path):
    with Image.open(path) as im:
        im.load()  # full decode after verify; verify alone is insufficient
        return ImageOps.exif_transpose(im).convert("RGB")


def normalized_array(path, size=224, mode="imagenet"):
    """float32 CHW; RGB/255 then optional fixed ImageNet normalization."""
    im = rgb_image(path).resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / np.float32(255.0)
    if mode == "imagenet":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
    elif mode != "unit":
        raise ValueError("mode must be imagenet or unit")
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def dhash(im):
    a = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big")


class BKTree:
    """Exact Hamming-radius search over 64-bit hashes, no approximate index."""
    def __init__(self):
        self.root = None

    def query(self, value, radius):
        stack = [self.root] if self.root else []
        while stack:
            old, indices, children = stack.pop()
            d = (old ^ value).bit_count()
            if d <= radius:
                for idx in indices:
                    yield idx, d
            stack.extend(child for k, child in children.items() if d-radius <= k <= d+radius)

    def add(self, value, idx):
        if self.root is None:
            self.root = [value, [idx], {}]
            return
        node = self.root
        while True:
            d = (node[0] ^ value).bit_count()
            if d == 0:
                node[1].append(idx)
                return
            if d not in node[2]:
                node[2][d] = [value, [idx], {}]
                return
            node = node[2][d]


def inspect(path, root):
    row = {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size}
    issues = []
    m = PATTERN.fullmatch(path.name)
    if m and 0 <= int(m[1]) <= 116:
        row.update(age=int(m[1]), class_id=age_class(int(m[1])))
    else:
        issues.append("invalid_filename_or_label")
    try:
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Image.open(path) as im:
                row.update(width=im.width, height=im.height, mode=im.mode, format=im.format)
                im.verify()
            im = rgb_image(path)
            row["pixel_sha256"] = hashlib.sha256(
                f"{im.width}x{im.height}:RGB:".encode() + im.tobytes()).hexdigest()
            row["dhash"] = f"{dhash(im):016x}"
            a = np.asarray(im.convert("L"), dtype=np.float32)
            lap = -4*a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
            row["laplacian_variance"] = float(lap.var()) if lap.size else 0.0
            row["gray_mean"] = float(a.mean())
            row["dark_fraction"] = float((a < 10).mean())
            row["bright_fraction"] = float((a > 245).mean())
            row["decode_warnings"] = " | ".join(str(w.message) for w in caught)
        if row["decode_warnings"]:
            issues.append("decoder_warning_review")
    except Exception as e:
        issues.append("decode_error:" + type(e).__name__ + ":" + str(e))
    row["issues"] = " | ".join(issues)
    return row


def split_rows(rows, seed=42, person_ids=None):
    rng = np.random.default_rng(seed)
    if person_ids is not None:
        from sklearn.model_selection import StratifiedGroupKFold
        if any(r["path"] not in person_ids or not person_ids[r["path"]].strip() for r in rows):
            raise ValueError("person_ids must cover every retained path with a nonempty reliable ID")
        y = np.array([r["class_id"] for r in rows])
        groups = np.array([person_ids[r["path"]] for r in rows])
        if len(set(groups)) < 20 or min(Counter(y).values()) < 20:
            raise ValueError("20-fold grouping requires >=20 groups and >=20 records per class")
        folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
        order = rng.permutation(20)
        for f, (_, indices) in enumerate(folds.split(np.zeros(len(rows)), y, groups)):
            split = "train" if order[f] < 14 else "val" if order[f] < 17 else "test"
            for idx in indices:
                rows[idx].update(split=split, person_id=str(groups[idx]))
    else:
        for c in range(7):
            members = [r for r in rows if r["class_id"] == c]
            if len(members) < 3:
                raise ValueError(f"Class {c} needs at least 3 samples, found {len(members)}")
            indices = rng.permutation(len(members))
            desired = np.array([0.70, 0.15, 0.15]) * len(members)
            counts = np.floor(desired).astype(int)
            # Largest remainder with stable tie-breaking, then guarantee >=1/split.
            for k in np.argsort(-(desired-counts), kind="stable")[:len(members)-counts.sum()]:
                counts[k] += 1
            for k in np.flatnonzero(counts == 0):
                donor = int(counts.argmax())
                counts[donor] -= 1
                counts[k] += 1
            start = 0
            for name, n in zip(("train", "val", "test"), counts):
                for i in indices[start:start+n]:
                    members[i]["split"] = name
                start += n
    for split in ("train", "val", "test"):
        if set(r["class_id"] for r in rows if r["split"] == split) != set(range(7)):
            raise ValueError(f"Not all 7 classes represented in {split}")
    for field in ("sha256", "pixel_sha256") + (("person_id",) if person_ids is not None else ()):
        sets = [{r[field] for r in rows if r["split"] == s} for s in ("train", "val", "test")]
        if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise AssertionError(f"Cross-split leakage by {field}")


def plots(all_rows, kept, out):
    ages_all = Counter(r["age"] for r in all_rows if "age" in r)
    ages_kept = Counter(r["age"] for r in kept)
    write_csv(out / "age_counts.csv", [{"age": age, "valid_label_before_cleaning": ages_all[age],
              "retained": ages_kept[age]} for age in range(117)])
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(range(117), [ages_all[x] for x in range(117)], label="До очистки по корректным меткам", color="#a6b8c5")
    ax.bar(range(117), [ages_kept[x] for x in range(117)], label="После очистки", color="#35566b", width=.6)
    ax.set(xlabel="Возраст по метке, лет", ylabel="Количество изображений", xlim=(-1, 117))
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "age_distribution.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    values = [sum(r["class_id"] == c for r in kept) for c in range(7)]
    ax.bar(LABELS, values, color="#35566b")
    for i, n in enumerate(values): ax.text(i, n, str(n), ha="center", va="bottom")
    ax.set(xlabel="Возрастная категория, лет", ylabel="Количество после очистки", ylim=(0, max(values)*1.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "category_distribution.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    for s, color in zip(("train", "val", "test"), ("#35566b", "#8aaba4", "#cbb587")):
        counts = np.array([sum(r["split"] == s and r["class_id"] == c for r in kept) for c in range(7)])
        ax.plot(LABELS, counts/counts.sum()*100, "o-", label=s, color=color)
    ax.set(xlabel="Возрастная категория, лет", ylabel="Доля внутри выборки, %")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "split_distribution.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].hist([r["laplacian_variance"] for r in all_rows if "laplacian_variance" in r], bins=60, color="#35566b")
    axes[0].set(xlabel="Дисперсия лапласиана", ylabel="Количество", yscale="log")
    axes[1].hist([r["gray_mean"] for r in all_rows if "gray_mean" in r], bins=40, color="#8aaba4")
    axes[1].set(xlabel="Средняя яркость от 0 до 255", ylabel="Количество")
    fig.tight_layout(); fig.savefig(out / "quality_distribution.png", dpi=180); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export-images", action="store_true")
    p.add_argument("--person-ids", type=Path, help="CSV with path,person_id; externally verified IDs only")
    p.add_argument("--near-radius", type=int, default=4)
    a = p.parse_args()
    if a.size < 8 or not 0 <= a.near_radius <= 8:
        p.error("size >=8 and 0<=near-radius<=8 required")
    if a.output.exists() and any(a.output.iterdir()):
        p.error("Use a new/empty output folder to avoid stale results")
    a.output.mkdir(parents=True, exist_ok=True)
    files = sorted(x for x in a.input.rglob("*") if x.is_file() and not x.name.startswith("."))
    images = [x for x in files if x.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not images: raise ValueError("No images found; no empirical statistics were produced")
    rows = []
    for i, f in enumerate(images):
        rows.append(inspect(f, a.input))
        if (i+1) % 2000 == 0: print(f"Decoded {i+1}/{len(images)}", flush=True)
    audit_fields = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(a.output / "audit.csv", rows, audit_fields)
    write_csv(a.output / "issues.csv", [r for r in rows if r["issues"]], audit_fields)
    candidates = [r.copy() for r in rows if not r["issues"]]
    groups = defaultdict(list)
    for r in candidates: groups[r["pixel_sha256"]].append(r)
    kept, duplicates, conflicts = [], [], []
    for h, members in groups.items():
        if len({r["age"] for r in members}) > 1:
            conflicts.extend(dict(r, reason="same_pixels_conflicting_ages") for r in members)
            continue
        kept.append(members[0])  # lexically first input path
        duplicates.extend(dict(r, kept_path=members[0]["path"]) for r in members[1:])
    write_csv(a.output / "exact_duplicates_removed.csv", duplicates, audit_fields + ["kept_path"])
    write_csv(a.output / "conflicts_excluded.csv", conflicts, audit_fields + ["reason"])
    ids = None
    if a.person_ids:
        with a.person_ids.open(encoding="utf-8-sig", newline="") as f:
            id_rows = list(csv.DictReader(f))
        ids = {r["path"]: r["person_id"] for r in id_rows}
        if len(ids) != len(id_rows): raise ValueError("Duplicate paths in ID table")
    kept.sort(key=lambda r:r["path"])
    split_rows(kept, a.seed, ids)
    tree = BKTree(); near = []; cross = 0
    for i, r in enumerate(kept):
        value = int(r["dhash"], 16)
        for j, distance in tree.query(value, a.near_radius):
            other = kept[j]
            across = r["split"] != other["split"]
            cross += int(across)
            near.append({"path_a": other["path"], "path_b": r["path"], "hamming": distance,
                         "split_a": other["split"], "split_b": r["split"], "cross_split": across})
        tree.add(value, i)
    write_csv(a.output / "near_duplicate_candidates.csv", near,
              ["path_a", "path_b", "hamming", "split_a", "split_b", "cross_split"])
    manifest_fields = ["path", "prepared_path", "age", "class_id", "class_label", "split", "person_id", "sha256", "pixel_sha256"]
    for r in kept:
        r["class_label"] = LABELS[r["class_id"]]
        r["prepared_path"] = ""
        if a.export_images:
            rel = Path("images") / r["split"] / f"{r['class_id']:02d}" / (r["pixel_sha256"] + ".png")
            dest = a.output / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            rgb_image(a.input / r["path"]).resize((a.size, a.size), Image.Resampling.BILINEAR).save(dest)
            r["prepared_path"] = rel.as_posix()
    write_csv(a.output / "manifest.csv", kept, manifest_fields)
    for s in ("train", "val", "test"):
        write_csv(a.output / f"{s}.csv", [r for r in kept if r["split"] == s], manifest_fields)
    plots(rows, kept, a.output)
    category = [{"class_id": c, "category": LABELS[c],
                 "before_cleaning": sum(r.get("class_id") == c for r in rows),
                 "retained": sum(r["class_id"] == c for r in kept),
                 **{s:sum(r["class_id"] == c and r["split"] == s for r in kept) for s in ("train", "val", "test")}}
                for c in range(7)]
    write_csv(a.output / "category_counts.csv", category)
    good = [r for r in rows if "gray_mean" in r]
    counts = [r["retained"] for r in category]
    summary = {
        "status": "empirical_analysis_completed", "image_files": len(images),
        "ignored_non_image_files": len(files)-len(images), "invalid_labels": sum("invalid_filename" in r["issues"] for r in rows),
        "decode_errors": sum("decode_error" in r["issues"] for r in rows),
        "decoder_warnings": sum("decoder_warning" in r["issues"] for r in rows),
        "excluded_issue_files": sum(bool(r["issues"]) for r in rows),
        "byte_duplicate_excess_readable": sum(n-1 for n in Counter(r["sha256"] for r in good).values()),
        "pixel_duplicate_groups_valid": sum(len(v)>1 for v in groups.values()),
        "pixel_duplicate_excess_valid": sum(len(v)-1 for v in groups.values()),
        "duplicates_removed": len(duplicates), "conflicting_age_files_excluded": len(conflicts),
        "retained_images": len(kept), "age_min_retained": min(r["age"] for r in kept),
        "age_max_retained": max(r["age"] for r in kept),
        "dimensions": dict(Counter(f"{r['width']}x{r['height']}" for r in good)),
        "modes": dict(Counter(r["mode"] for r in good)), "formats": dict(Counter(r["format"] for r in good)),
        "quality_flags_review_only": {"laplacian_variance_lt_50": sum(r["laplacian_variance"] < 50 for r in good),
            "mean_gray_lt_40": sum(r["gray_mean"] < 40 for r in good),
            "mean_gray_gt_215": sum(r["gray_mean"] > 215 for r in good)},
        "quality_quantiles": {k:dict(zip(["min", "p25", "median", "p75", "max"],
                 np.quantile([r[k] for r in good], [0, .25, .5, .75, 1]).tolist()))
                 for k in ("laplacian_variance", "gray_mean")},
        "near_dhash_radius": a.near_radius, "near_candidate_pairs": len(near), "near_candidate_pairs_cross_split": cross,
        "near_candidates_auto_removed": False, "identity_grouping": ids is not None,
        "identity_disjointness_guaranteed": ids is not None,
        "category_counts": category, "imbalance_max_min": max(counts)/min(counts),
        "split_counts": dict(Counter(r["split"] for r in kept)),
        "config": {"size": a.size, "seed": a.seed, "normalization_default": "imagenet",
                   "resize": "RGB bilinear square", "export_images": a.export_images},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "Pillow": PIL.__version__, "matplotlib": matplotlib.__version__},
        "manifest_sha256": hashlib.sha256((a.output / "manifest.csv").read_bytes()).hexdigest(),
        "checks": {"all_seven_classes_each_split": True, "exact_hashes_disjoint": True,
                   "images_accounted_for": len(rows) == sum(bool(r["issues"]) for r in rows)+len(duplicates)+len(conflicts)+len(kept)}
    }
    # Training-only weights for a future loss, never computed from val/test.
    train_counts = [r["train"] for r in category]
    ntrain = sum(train_counts)
    summary["class_weights_train"] = [ntrain/(7*n) for n in train_counts]
    (a.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
