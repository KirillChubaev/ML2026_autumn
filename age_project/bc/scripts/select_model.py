"""Freeze a model chosen exclusively by validation results before opening test."""
import csv,hashlib,json,math
from datetime import datetime,timezone
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score
from model_core import BC,image_batches,load_checkpoint,read_rows,save_checkpoint,seed_everything,write_json


def main():
    target=BC/"results/selected_model.json"
    if target.exists():raise ValueError("Selection is already frozen; do not revise after test")
    experiments=[json.loads(p.read_text(encoding="utf-8")) for p in (BC/"results/experiments").glob("*/metrics.json")]
    if len({r["architecture"] for r in experiments})<2:raise ValueError("Two architectures must be compared first")
    experiments.sort(key=lambda r:(-r["validation"]["macro_f1"],r["validation"]["loss"]))
    rows=[]
    for r in experiments:
        rows.append(dict(experiment=r["experiment"],architecture=r["architecture"],head_type=r["head_type"],
                         weighted=r["class_weighted"],flip=r.get("augmentation_flip",False),
                         best_epoch=r["best_epoch"],epochs=r["epochs_trained"],val_accuracy=r["validation"]["accuracy"],
                         val_macro_f1=r["validation"]["macro_f1"],val_balanced_accuracy=r["validation"]["balanced_accuracy"],
                         val_loss=r["validation"]["loss"],seconds=r["elapsed_seconds"],
                         trainable_parameters=r["trainable_parameters"],checkpoint=r["checkpoint"]))
    with (BC/"results/model_comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    best=experiments[0];source=BC/best["checkpoint"];dest=BC/"models/best_age_model.pt"
    seed_everything(threads=6);model,_=load_checkpoint(source);model.to(memory_format=torch.channels_last)
    validation=read_rows("val");labels=torch.tensor([int(r["class_id"]) for r in validation])
    with torch.inference_mode():
        if best["backbone_frozen"]:
            features=torch.from_numpy(np.load(BC/"cache"/(best["architecture"]+"_val.npy"),allow_pickle=False))
            logits=torch.cat([model.classify(batch) for batch in features.split(1024)])
        else:
            outputs=[]
            for start,x in image_batches(validation,32):
                outputs.append(model(x))
                if start%512<32:print(json.dumps({"calibration_val_processed":start+len(x),"total":len(validation)}),flush=True)
            logits=torch.cat(outputs)
    logits=logits.detach().double()
    val_prediction=logits.argmax(1).numpy();val_truth=labels.numpy()
    assert abs(float((val_prediction==val_truth).mean())-best["validation"]["accuracy"])<1e-8
    assert abs(f1_score(val_truth,val_prediction,average="macro",zero_division=0)-best["validation"]["macro_f1"])<1e-8
    log_temperature=torch.nn.Parameter(torch.zeros((),dtype=torch.float64))
    optimizer=torch.optim.LBFGS([log_temperature],lr=.1,max_iter=80,line_search_fn="strong_wolfe")
    before=float(F.cross_entropy(logits,labels))
    def closure():
        optimizer.zero_grad();temperature=log_temperature.clamp(math.log(.05),math.log(10)).exp()
        loss=F.cross_entropy(logits/temperature,labels);loss.backward();return loss
    optimizer.step(closure)
    temperature=float(log_temperature.detach().clamp(math.log(.05),math.log(10)).exp())
    after=float(F.cross_entropy(logits/temperature,labels))
    if after>before:temperature=1.;after=before
    assert torch.equal(logits.argmax(1),(logits/temperature).argmax(1)) and after<=before+1e-8
    model.temperature.fill_(temperature)
    calibration=dict(method="single positive temperature fitted by val cross entropy",fit_split="val",n=len(validation),
                     temperature=temperature,val_cross_entropy_before=before,val_cross_entropy_after=after,
                     argmax_predictions_unchanged=True,validation_predictions_reproduced=True,test_used=False)
    write_json(BC/"results/calibration.json",calibration)
    best=dict(best);best["temperature_scaling"]=calibration
    save_checkpoint(dest,model,best)
    selected=dict(selected_at_utc=datetime.now(timezone.utc).isoformat(),criterion="highest validation macro F1, then lowest val cross entropy",
                  test_has_not_been_used_for_selection=True,experiment=best["experiment"],metadata=best,
                  checkpoint="models/best_age_model.pt",checkpoint_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                  experiment_manifest_sha256=hashlib.sha256((BC/"data/manifest.csv").read_bytes()).hexdigest(),
                  compared_experiments=len(experiments))
    write_json(target,selected);print(json.dumps(selected,ensure_ascii=True,indent=2),flush=True)


if __name__=="__main__":main()
