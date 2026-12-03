"""Train age classifiers on fixed CNN features; select epochs by val macro F1."""
import argparse,csv,hashlib,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from model_core import AgeNet,BC,LABELS,read_rows,save_checkpoint,seed_everything,write_json


@torch.inference_mode()
def assess(model,x,y,weights=None):
    model.head.eval();outputs=[]
    for batch in x.split(1024):outputs.append(model.classify(batch))
    logits=torch.cat(outputs);pred=logits.argmax(1).numpy();truth=y.numpy()
    return {"loss":float(F.cross_entropy(logits,y)),
            "objective":float(F.cross_entropy(logits,y,weight=weights)),
            "accuracy":accuracy_score(truth,pred),"macro_f1":f1_score(truth,pred,average="macro",zero_division=0),
            "balanced_accuracy":balanced_accuracy_score(truth,pred)}


def train(architecture,variant,flip=False):
    seed_everything(threads=4)
    name=architecture+"_"+variant+("_flip" if flip else "")
    out=BC/"results/experiments"/name;out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists():raise ValueError(f"Completed experiment exists: {name}")
    train_rows,val_rows=read_rows("train"),read_rows("val")
    def cached(split,suffix=""):
        path=BC/"cache"/f"{architecture}_{split}{suffix}.npy"
        meta=json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["manifest_sha256"]==hashlib.sha256((BC/"data/manifest.csv").read_bytes()).hexdigest()
        expected=train_rows if split=="train" else val_rows
        assert meta["rows_sha256"]==hashlib.sha256("\n".join(r["path"] for r in expected).encode()).hexdigest()
        return torch.from_numpy(np.load(path,allow_pickle=False))
    xt=cached("train");xv=cached("val")
    yt=torch.tensor([int(r["class_id"]) for r in train_rows]);yv=torch.tensor([int(r["class_id"]) for r in val_rows])
    xfit,yfit=xt,yt
    if flip:xfit=torch.cat([xt,cached("train","_flip")]);yfit=torch.cat([yt,yt])
    weighted=variant!="linear_unweighted";head="mlp" if variant.startswith("mlp") else "linear"
    model=AgeNet(architecture,head,pretrained=False)
    model.backbone.load_state_dict(torch.load(BC/"cache"/(architecture+"_imagenet.pt"),map_location="cpu",weights_only=True))
    model.backbone.requires_grad_(False);model.backbone.eval()
    model.feature_mean.copy_(xt.mean(0));model.feature_std.copy_(xt.std(0,unbiased=False).clamp_min(.001))
    weights=(len(yt)/(7*torch.bincount(yt,minlength=7))).float() if weighted else None
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=.001,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",patience=3,factor=.5)
    history=[];best_score=-1;best_loss=float("inf");best_state=None;stale=0;t=time.perf_counter()
    for epoch in range(1,41):
        model.head.train();indices=torch.randperm(len(xfit))
        for batch in indices.split(256):
            logits=model.classify(xfit[batch]);loss=F.cross_entropy(logits,yfit[batch],weight=weights)
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        tr=assess(model,xt,yt,weights);va=assess(model,xv,yv)
        row={"epoch":epoch,"train_loss":tr["loss"],"train_objective":tr["objective"],"train_accuracy":tr["accuracy"],
             "train_macro_f1":tr["macro_f1"],"val_loss":va["loss"],"val_accuracy":va["accuracy"],
             "val_macro_f1":va["macro_f1"],"lr":optimizer.param_groups[0]["lr"],"elapsed_seconds":time.perf_counter()-t}
        history.append(row)
        with (out/"history.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
        print(json.dumps({"experiment":name,**row}),flush=True)
        improved=va["macro_f1"]>best_score+.0001 or (abs(va["macro_f1"]-best_score)<=.0001 and va["loss"]<best_loss)
        if improved:
            best_score,best_loss=va["macro_f1"],va["loss"]
            best_state={k:v.detach().clone() for k,v in model.head.state_dict().items()};best_epoch=epoch;stale=0
        else:stale+=1
        scheduler.step(va["macro_f1"])
        if stale>=8:break
    model.head.load_state_dict(best_state);final=assess(model,xv,yv)
    metadata={"experiment":name,"architecture":architecture,"head_type":head,"pretrained_weights":model.pretrained_weights,
              "backbone_frozen":True,"feature_standardization":"mean/std from original training features only",
              "class_labels":LABELS,"input_size":224,"input_mean":[.485,.456,.406],"input_std":[.229,.224,.225],
              "class_weighted":weighted,"augmentation_flip":flip,"optimizer":"AdamW","initial_lr":.001,
              "batch_size":256,"weight_decay":.01,"epochs_max":40,"patience":8,"best_epoch":best_epoch,
              "epochs_trained":len(history),"validation":final,"elapsed_seconds":time.perf_counter()-t,
              "trainable_parameters":sum(p.numel() for p in model.head.parameters()),
              "total_parameters":sum(p.numel() for p in model.parameters()),
              "manifest_sha256":hashlib.sha256((BC/"data/manifest.csv").read_bytes()).hexdigest(),
              "seed":42,"torch":torch.__version__,"checkpoint":f"models/{name}.pt"}
    save_checkpoint(BC/metadata["checkpoint"],model,metadata);write_json(out/"metrics.json",metadata)
    print(json.dumps({"finished":name,"best_epoch":best_epoch,"validation":final}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--architecture",choices=["mobilenet_v2","resnet18"],required=True)
    p.add_argument("--variant",choices=["all","linear_unweighted","linear_weighted","mlp_weighted"],default="all")
    p.add_argument("--flip",action="store_true");a=p.parse_args()
    variants=["linear_unweighted","linear_weighted","mlp_weighted"] if a.variant=="all" else [a.variant]
    for variant in variants:train(a.architecture,variant,a.flip)


if __name__=="__main__":main()
