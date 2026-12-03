"""Shared, offline model definition and exactly matched preprocessing."""
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import models

BC=Path(__file__).resolve().parents[1]
PROJECT=BC.parent
LABELS=["0–12","13–17","18–30","31–44","45–54","55–64","65+"]
MEAN=(.485,.456,.406); STD=(.229,.224,.225)


def seed_everything(seed=42, threads=6):
    for folder in ("cache","models","results"):(BC/folder).mkdir(parents=True,exist_ok=True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(threads)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    torch.use_deterministic_algorithms(True)
    torch.hub.set_dir(str(BC/"cache/torch"))


def read_rows(split=None):
    with (BC/"data/manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        return [r for r in csv.DictReader(f) if split is None or r["split"]==split]


def image_path(row):
    return PROJECT/"results_final"/row["prepared_path"]


def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((224,224),Image.Resampling.BILINEAR)).copy()


def to_tensor(images):
    x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous(memory_format=torch.channels_last).float().div_(255)
    mean=torch.tensor(MEAN).view(1,3,1,1);std=torch.tensor(STD).view(1,3,1,1)
    return x.sub_(mean).div_(std)


def image_batches(rows,batch_size=32,flip=False,paths=None):
    paths=paths or [image_path(r) for r in rows]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(paths),batch_size):
            images=list(pool.map(load_rgb,paths[start:start+batch_size]))
            if flip:images=[np.flip(im,axis=1).copy() for im in images]
            yield start,to_tensor(images)


class AgeNet(nn.Module):
    def __init__(self,architecture,head="linear",pretrained=False):
        super().__init__();self.architecture=architecture;self.head_type=head
        if architecture=="resnet18":
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            m=models.resnet18(weights=weights);self.dim=m.fc.in_features
            self.backbone=nn.Sequential(*list(m.children())[:-1])
            self.pretrained_weights="ResNet18_Weights.IMAGENET1K_V1"
        elif architecture=="mobilenet_v2":
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
            m=models.mobilenet_v2(weights=weights);self.dim=m.last_channel
            self.backbone=nn.Sequential(m.features,nn.AdaptiveAvgPool2d(1))
            self.pretrained_weights="MobileNet_V2_Weights.IMAGENET1K_V2"
        else:raise ValueError(architecture)
        self.register_buffer("feature_mean",torch.zeros(self.dim))
        self.register_buffer("feature_std",torch.ones(self.dim))
        self.register_buffer("temperature",torch.tensor(1.0))
        self.head=nn.Linear(self.dim,7) if head=="linear" else nn.Sequential(
            nn.Linear(self.dim,128),nn.ReLU(),nn.Dropout(.35),nn.Linear(128,7))

    def features(self,x):return self.backbone(x).flatten(1)
    def classify(self,features):return self.head((features-self.feature_mean)/self.feature_std)
    def forward(self,x):return self.classify(self.features(x))/self.temperature


def save_checkpoint(path,model,metadata):
    path.parent.mkdir(parents=True,exist_ok=True)
    # Strip subclasses such as torch.torch_version.TorchVersion so the file
    # remains compatible with the restricted weights_only=True loader.
    plain_metadata=json.loads(json.dumps(metadata))
    torch.save({"state_dict":model.state_dict(),"metadata":plain_metadata},path)


def load_checkpoint(path):
    obj=torch.load(path,map_location="cpu",weights_only=True)
    meta=obj["metadata"]
    model=AgeNet(meta["architecture"],meta["head_type"],pretrained=False)
    if "temperature" not in obj["state_dict"]:obj["state_dict"]["temperature"]=torch.tensor(1.0)
    model.load_state_dict(obj["state_dict"]);model.eval()
    return model,meta


@torch.inference_mode()
def predict_arrays(model,images):
    return model(to_tensor(images)).softmax(1).numpy()


def write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
