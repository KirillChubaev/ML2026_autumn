"""Integration checks on explicitly synthetic images, not UTKFace statistics."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from prepare_data import age_class, normalized_array, split_rows, BKTree, PATTERN
from data_loader import AgeDataset


def main():
    assert PATTERN.fullmatch("1_0_0_20161219140623097.jpg.chip.jpg")
    assert PATTERN.fullmatch("1_0_0_20161219140623097.jpg")
    assert not PATTERN.fullmatch("1_0_0_20161219140623097.arbitrary.jpg")
    boundaries = [(0,0),(12,0),(13,1),(17,1),(18,2),(30,2),(31,3),(44,3),
                  (45,4),(54,4),(55,5),(64,5),(65,6),(116,6)]
    for age, expected in boundaries:
        assert age_class(age) == expected
    for invalid in (-1, 117):
        try: age_class(invalid)
        except ValueError: pass
        else: raise AssertionError("Invalid age accepted")
    tree = BKTree(); hashes = [0,1,3,7,255,1 << 60]
    for i, h in enumerate(hashes): tree.add(h, i)
    for h in hashes:
        assert sorted(tree.query(h, 2)) == [(i,(h^other).bit_count()) for i,other in enumerate(hashes) if (h^other).bit_count()<=2]
    with tempfile.TemporaryDirectory(prefix="age_pipeline_") as tmp:
        tmp = Path(tmp); raw = tmp / "raw"; raw.mkdir()
        rng = np.random.default_rng(2026)
        for c, age in enumerate((5,15,25,40,50,60,75)):
            for i in range(20):
                Image.fromarray(rng.integers(0,256,(32,32,3),dtype=np.uint8)).save(
                    raw / f"{age}_0_0_201701010000{c:02d}{i:03d}.jpg")
        # One exact duplicate, two files with the same pixels but conflicting ages.
        first = sorted(raw.iterdir())[0]
        (raw / "15_0_0_20170102000000000.jpg").write_bytes(first.read_bytes())
        # first's age may be 15; use a guaranteed different conflict label.
        original_age = int(first.name.split("_")[0])
        conflict_age = 80 if original_age != 80 else 5
        (raw / f"{conflict_age}_0_0_20170103000000000.jpg").write_bytes(first.read_bytes())
        another = sorted(raw.iterdir())[5]
        (raw / (another.name.replace("20170101", "20170104"))).write_bytes(another.read_bytes())
        (raw / "5_0_0_20170105000000000.jpg").write_bytes(b"not an image")
        Image.new("RGB", (32,32)).save(raw / "invalid.jpg")
        for run in ("one", "two"):
            subprocess.run([sys.executable, str(Path(__file__).with_name("prepare_data.py")),
                            "--input", str(raw), "--output", str(tmp/run), "--export-images"],
                            check=True, stdout=subprocess.DEVNULL)
        a = json.loads((tmp/"one"/"summary.json").read_text(encoding="utf-8"))
        assert a["decode_errors"] == 1 and a["invalid_labels"] == 1
        assert a["duplicates_removed"] == 1 and a["conflicting_age_files_excluded"] == 3
        assert all(a["checks"].values())
        assert (tmp/"one"/"manifest.csv").read_bytes() == (tmp/"two"/"manifest.csv").read_bytes()
        ds = AgeDataset(tmp/"one"/"manifest.csv", tmp/"one", "train")
        x, y = next(ds.batches(8))
        assert x.shape == (8,3,224,224) and x.dtype == np.float32 and y.dtype == np.int64
        solid = raw / "solid.png"; Image.new("RGB", (4,4), (255,0,127)).save(solid)
        unit = normalized_array(solid, 8, "unit")
        assert np.allclose(unit[:,0,0], [1,0,127/255])
        normalized = normalized_array(solid, 8, "imagenet")
        assert np.allclose(normalized[:,0,0], (np.array([1,0,127/255])-[.485,.456,.406])/[.229,.224,.225])
        # Grouped branch: each reliable synthetic person has two records.
        rows = [dict(path=f"{c}_{i}_{j}",class_id=c,sha256=f"{c}_{i}_{j}",pixel_sha256=f"{c}_{i}_{j}")
                for c in range(7) for i in range(30) for j in range(2)]
        ids = {r["path"]:r["path"].rsplit("_",1)[0] for r in rows}
        split_rows(rows, 42, ids)
        assert len({r["split"] for r in rows}) == 3
    print("PASS: boundaries, invalid age, BK-tree versus brute force, corrupted and invalid files,")
    print("exact duplicates, conflicting ages, deterministic split, normalization, batches, reliable ID grouping")


if __name__ == "__main__":
    main()
