"""Create a fresh sibling run without deleting or overwriting completed results."""
import argparse,re,shutil
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument("--name",required=True);a=p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",a.name):p.error("Use only Latin letters, numbers, underscores and hyphens")
    source=Path(__file__).resolve().parents[1];target=(source.parent/a.name).resolve()
    if not target.is_relative_to(source.parent.resolve()) or target.exists():p.error("Destination must be a new sibling folder")
    target.mkdir()
    for directory in ("scripts","demo","runtime","sources","external"):
        if not (source/directory).is_dir():continue
        shutil.copytree(source/directory,target/directory,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for directory in ("data","cache","results","models","qa"):(target/directory).mkdir(exist_ok=True)
    for filename in ("requirements.txt","Start_Demo.cmd","Start_Demo.ps1"):
        shutil.copy2(source/filename,target/filename)
    for filename in ("face_detection_yunet_2023mar.onnx","YUNET_LICENSE.txt"):
        if (source/"models"/filename).exists():shutil.copy2(source/"models"/filename,target/"models"/filename)
    print(target)
    print("Fresh code and assets copied. No trained weights, split, features, or experiment results copied.")
    print("Create a Python environment, then run scripts/prepare_experiment.py and scripts/run_baselines.py.")


if __name__=="__main__":main()
