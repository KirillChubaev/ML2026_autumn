"""Framework-independent map-style dataset, also accepted by torch DataLoader.

Paths in prepared_path are relative to the preparation output directory.
Paths in path are relative to the original input directory.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from prepare_data import normalized_array


class AgeDataset:
    def __init__(self, manifest, root, split=None, size=224,
                 normalization="imagenet", prepared=True):
        self.root, self.size = Path(root), size
        self.normalization, self.prepared = normalization, prepared
        with Path(manifest).open(encoding="utf-8-sig", newline="") as f:
            self.rows = [r for r in csv.DictReader(f) if split is None or r["split"] == split]
        if not self.rows:
            raise ValueError("Empty selection")
        for r in self.rows:
            key = "prepared_path" if self.prepared else "path"
            if not r[key] or not (self.root / r[key]).is_file():
                raise FileNotFoundError(f"Missing {key}: {r.get(key)}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        key = "prepared_path" if self.prepared else "path"
        x = normalized_array(self.root / r[key], self.size, self.normalization)
        return x, np.int64(r["class_id"])

    def batches(self, batch_size=32, shuffle=False, seed=42):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        indices = np.arange(len(self))
        if shuffle:
            np.random.default_rng(seed).shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch = [self[int(i)] for i in indices[start:start+batch_size]]
            yield np.stack([x for x, _ in batch]), np.array([y for _, y in batch], dtype=np.int64)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--originals", action="store_true")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--normalization", default="imagenet", choices=["imagenet", "unit"])
    a = p.parse_args()
    ds = AgeDataset(a.manifest, a.root, a.split, size=a.size, normalization=a.normalization, prepared=not a.originals)
    x, y = next(ds.batches())
    assert x.dtype == np.float32 and y.dtype == np.int64
    assert np.isfinite(x).all() and set(y.tolist()) <= set(range(7))
    print(json.dumps({"samples": len(ds), "batch_shape": list(x.shape), "dtype": str(x.dtype),
                      "labels_dtype": str(y.dtype), "min": float(x.min()), "max": float(x.max())}))


if __name__ == "__main__":
    main()
