"""Run two real transfer-learning baselines sequentially on CPU; do not touch test."""
import subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
for architecture in ("mobilenet_v2","resnet18"):
    for split in ("train","val"):
        subprocess.run([sys.executable,str(BASE/"extract_features.py"),"--architecture",architecture,
                        "--split",split,"--threads","6","--batch-size","32"],check=True)
    subprocess.run([sys.executable,str(BASE/"train_heads.py"),"--architecture",architecture],check=True)
subprocess.run([sys.executable,str(BASE/"validation_analysis.py")],check=True)
