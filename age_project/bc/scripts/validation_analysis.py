"""Analyze class-weight tradeoffs on val only; never opens test images."""
import csv,json
import numpy as np
import torch
from sklearn.metrics import classification_report
from model_core import BC,LABELS,load_checkpoint,read_rows,seed_everything,write_json


def main():
    seed_everything(threads=2);y=np.array([int(r["class_id"]) for r in read_rows("val")]);rows=[]
    features={}
    for path in sorted((BC/"results/experiments").glob("*/metrics.json")):
        meta=json.loads(path.read_text(encoding="utf-8"))
        if not meta["backbone_frozen"]:continue
        arch=meta["architecture"]
        if arch not in features:features[arch]=torch.from_numpy(np.load(BC/"cache"/(arch+"_val.npy"),allow_pickle=False))
        model,_=load_checkpoint(BC/meta["checkpoint"])
        with torch.inference_mode():pred=model.classify(features[arch]).argmax(1).numpy()
        report=classification_report(y,pred,labels=list(range(7)),target_names=LABELS,output_dict=True,zero_division=0)
        write_json(path.parent/"validation_class_report.json",report)
        rows.append(dict(experiment=meta["experiment"],val_accuracy=meta["validation"]["accuracy"],
                         val_macro_f1=meta["validation"]["macro_f1"],teen_precision=report[LABELS[1]]["precision"],
                         teen_recall=report[LABELS[1]]["recall"],teen_f1=report[LABELS[1]]["f1-score"]))
    with (BC/"results/validation_weight_tradeoff.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(rows,indent=2),flush=True)


if __name__=="__main__":main()
