"""Fine-tune only the last CNN block and head, with training-only image augmentation."""
import argparse,csv,hashlib,json,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image,ImageEnhance,ImageOps
import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score
from model_core import BC,image_batches,image_path,load_checkpoint,read_rows,save_checkpoint,seed_everything,to_tensor,write_json


def augment(item):
    path,seed=item;rng=np.random.default_rng(seed)
    with Image.open(path) as source:im=source.convert("RGB")
    if rng.random()<.5:im=ImageOps.mirror(im)
    im=ImageEnhance.Brightness(im).enhance(float(rng.uniform(.85,1.15)))
    im=ImageEnhance.Contrast(im).enhance(float(rng.uniform(.85,1.15)))
    im=ImageEnhance.Color(im).enhance(float(rng.uniform(.9,1.1)))
    return np.asarray(im.resize((224,224),Image.Resampling.BILINEAR)).copy()


@torch.inference_mode()
def validate(model,rows):
    model.eval();logits=[]
    for _,x in image_batches(rows,32):logits.append(model(x))
    logits=torch.cat(logits);truth=torch.tensor([int(r["class_id"]) for r in rows]);prediction=logits.argmax(1).numpy()
    return dict(loss=float(F.cross_entropy(logits,truth)),accuracy=accuracy_score(truth,prediction),
                macro_f1=f1_score(truth,prediction,average="macro",zero_division=0),
                balanced_accuracy=balanced_accuracy_score(truth,prediction))


def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--benchmark-only",action="store_true");a=p.parse_args()
    if (BC/"results/selected_model.json").exists():p.error("Model selection already frozen; do not fine-tune after test")
    seed_everything(threads=6);model,base=load_checkpoint(BC/a.checkpoint)
    model.to(memory_format=torch.channels_last);model.backbone.requires_grad_(False)
    block=model.backbone[-2] if base["architecture"]=="resnet18" else model.backbone[0][-3:]
    block.requires_grad_(True);model.head.requires_grad_(True)
    parameters=[{"params":list(block.parameters()),"lr":2e-5},{"params":list(model.head.parameters()),"lr":1e-4}]
    optimizer=torch.optim.AdamW(parameters,weight_decay=.01)
    train,val=read_rows("train"),read_rows("val");labels=torch.tensor([int(r["class_id"]) for r in train])
    weights=(len(train)/(7*torch.bincount(labels,minlength=7))).float() if base["class_weighted"] else None
    name=base["experiment"]+"_finetuned";out=BC/"results/experiments"/name;out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists():raise ValueError("Fine-tuning experiment already completed")
    if a.benchmark_only:
        model.backbone.eval();model.head.train();x=next(image_batches(train[:16],16))[1]
        t=time.perf_counter();loss=F.cross_entropy(model(x),labels[:16],weight=weights);loss.backward()
        seconds=time.perf_counter()-t
        print(json.dumps({"seconds_forward_backward_16":seconds,"rough_training_epoch_seconds":seconds*len(train)/16,
                          "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}),flush=True)
        return
    best={k:v.detach().clone() for k,v in model.state_dict().items()};best_va=base["validation"];best_epoch=0;stale=0
    rng=np.random.default_rng(42);history=[];t=time.perf_counter()
    for epoch in range(1,a.epochs+1):
        model.backbone.eval();model.head.train();order=rng.permutation(len(train));total_loss=0;total_correct=0;seen=0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0,len(order),32):
                idx=order[start:start+32]
                items=[(image_path(train[int(i)]),42+epoch*100000+int(i)) for i in idx]
                x=to_tensor(list(pool.map(augment,items)));y=labels[idx]
                logits=model(x);loss=F.cross_entropy(logits,y,weight=weights)
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5)
                optimizer.step()
                total_loss+=float(F.cross_entropy(logits.detach(),y,reduction="sum"));total_correct+=int((logits.argmax(1)==y).sum());seen+=len(idx)
                if start==0 or seen%1024<32:
                    print(json.dumps({"experiment":name,"epoch":epoch,"train_seen":seen,"train_total":len(train),"seconds":time.perf_counter()-t}),flush=True)
        va=validate(model,val)
        row=dict(epoch=epoch,train_loss=total_loss/seen,train_accuracy=total_correct/seen,val_loss=va["loss"],val_accuracy=va["accuracy"],
                 val_macro_f1=va["macro_f1"],elapsed_seconds=time.perf_counter()-t)
        history.append(row)
        with (out/"history.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
        improved=va["macro_f1"]>best_va["macro_f1"]+.0001 or (abs(va["macro_f1"]-best_va["macro_f1"])<=.0001 and va["loss"]<best_va["loss"])
        if improved:best_va=va;best_epoch=epoch;best={k:v.detach().clone() for k,v in model.state_dict().items()};stale=0
        else:stale+=1
        print(json.dumps({"epoch_finished":row,"best_epoch":best_epoch}),flush=True)
        if stale>=2:break
    model.load_state_dict(best)
    meta=dict(base);meta.update(experiment=name,backbone_frozen=False,fine_tuning_attempted=True,
        fine_tuning_base=base["experiment"],fine_tuning_block="layer4" if base["architecture"]=="resnet18" else "last 3 feature modules",
        batch_norm_statistics_frozen=True,augmentation_flip=True,image_augmentation="horizontal flip p=.5; brightness/contrast ±15%; saturation ±10%; train only",
        optimizer="AdamW",initial_lr=1e-4,backbone_lr=2e-5,batch_size=32,epochs_max=a.epochs,epochs_trained=len(history),best_epoch=best_epoch,patience=2,
        validation=best_va,elapsed_seconds=time.perf_counter()-t,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),checkpoint=f"models/{name}.pt",
        training_curve_note="Online unweighted CE and accuracy on augmented train; val unaugmented. Epoch 0 means the frozen baseline remained best.")
    save_checkpoint(BC/meta["checkpoint"],model,meta);write_json(out/"metrics.json",meta)
    print(json.dumps({"finished":name,"best_epoch":best_epoch,"validation":best_va}),flush=True)


if __name__=="__main__":main()
