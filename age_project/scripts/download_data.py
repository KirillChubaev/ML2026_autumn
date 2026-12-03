"""Download a pinned community copy; official conditions still apply.

Run only for non-commercial research. No authentication is required.
"""
import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REVISION = "e80f21fb21fa3631380c3cb634b79be3ac2f4cba"
URL = f"https://huggingface.co/datasets/py97/UTKFace-Cropped/resolve/{REVISION}/UTKFace.tar.gz?download=true"
EXPECTED_SHA256 = "2c0655397b498e81b82d685ee74bee8c2e4364a5897caf3afec6ea48929024a7"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--accept-research-terms", action="store_true", required=True)
    a = p.parse_args()
    a.data.mkdir(parents=True, exist_ok=True)
    archive = a.data / "UTKFace.tar.gz"
    if not archive.exists():
        part = archive.with_suffix(".part")
        req = urllib.request.Request(URL, headers={"User-Agent": "age-category-research/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r, part.open("wb") as f:
            shutil.copyfileobj(r, f)
        part.replace(archive)
    digest = sha256(archive)
    if EXPECTED_SHA256 and digest != EXPECTED_SHA256:
        raise ValueError("Archive SHA256 does not match the recorded copy")
    target = a.data / "raw"
    target.mkdir(exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        # Reject links and traversal before extracting any member.
        for m in tf.getmembers():
            resolved = (target / m.name).resolve()
            if not resolved.is_relative_to(target.resolve()) or m.issym() or m.islnk():
                raise ValueError(f"Unsafe archive member: {m.name}")
        tf.extractall(target, filter="data")
    provenance = {
        "checked_date_moscow": "2026-12-02",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "official_page": "https://susanqq.github.io/UTKFace/",
        "official_cropped_folder_status": "HTTP 404 on 2026-12-02",
        "download_url": URL, "mirror_revision": REVISION,
        "archive_bytes": archive.stat().st_size, "sha256": digest,
        "mirror_is_official": False,
        "official_archive_checksum_available": False,
        "terms": "Non-commercial research only; original image owners retain copyright.",
        "mirror_license_warning": "MIT metadata on mirror does not replace original image terms."
    }
    (a.data / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
