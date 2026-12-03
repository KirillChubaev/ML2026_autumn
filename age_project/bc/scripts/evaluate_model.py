"""One final evaluation of the previously frozen winner; no training or selection."""
import argparse,csv,hashlib,io,json,time
from collections import Counter,defaultdict
from datetime import datetime,timezone
import numpy as np
from PIL import Image,ImageFilter
import torch
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,confusion_matrix,f1_score,log_loss
from model_core import BC,PROJECT,LABELS,image_batches,image_path,load_checkpoint,load_rgb,read_rows,seed_everything,to_tensor,write_json


def metrics(y,p):
    pred=p.argmax(1);onehot=np.eye(7)[y];confidence=p.max(1);correct=pred==y
    ece=0
    for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
        mask=(confidence>=lo)&(confidence<(hi if hi<1 else 1.00001))
        if mask.any():ece+=mask.mean()*abs(correct[mask].mean()-confidence[mask].mean())
    return dict(n=len(y),accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),
                macro_f1=f1_score(y,pred,average="macro",zero_division=0),weighted_f1=f1_score(y,pred,average="weighted",zero_division=0),
                cross_entropy=log_loss(y,p,labels=list(range(7))),brier_multiclass=float(np.square(p-onehot).sum(1).mean()),
                ece_15_bins=float(ece),mean_absolute_class_distance=float(np.abs(pred-y).mean()),
                within_one_class_accuracy=float((np.abs(pred-y)<=1).mean()))


@torch.inference_mode()
def infer(model,rows,batch_size=32):
    result=[];uncalibrated=[];t=time.perf_counter()
    for start,x in image_batches(rows,batch_size):
        logits=model(x)
        result.append(logits.softmax(1).numpy());uncalibrated.append((logits*model.temperature).softmax(1).numpy())
        if start==0 or (start+len(x))%512<batch_size:
            print(json.dumps({"test_done":start+len(x),"total":len(rows),"seconds":time.perf_counter()-t}),flush=True)
    return np.concatenate(result),np.concatenate(uncalibrated),time.perf_counter()-t


def main():
    p=argparse.ArgumentParser();p.add_argument("--degradation-per-class",type=int,default=50);a=p.parse_args()
    seed_everything(threads=6)
    selected=json.loads((BC/"results/selected_model.json").read_text(encoding="utf-8"))
    model_path=BC/selected["checkpoint"]
    assert hashlib.sha256(model_path.read_bytes()).hexdigest()==selected["checkpoint_sha256"]
    assert hashlib.sha256((BC/"data/manifest.csv").read_bytes()).hexdigest()==selected["experiment_manifest_sha256"]
    if (BC/"results/test_metrics.json").exists():raise ValueError("Final test already recorded; do not rerun for model selection")
    model,metadata=load_checkpoint(model_path);model.to(memory_format=torch.channels_last)
    rows=read_rows("test");y=np.array([int(r["class_id"]) for r in rows])
    prob,uncalibrated_prob,seconds=infer(model,rows);pred=prob.argmax(1)
    assert prob.shape==(len(rows),7) and np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-5)
    np.savez_compressed(BC/"results/test_predictions.npz",truth=y,prediction=pred,probabilities=prob,uncalibrated_probabilities=uncalibrated_prob)
    fields=["path","photo_group","age","true_class","predicted_class","true_category","predicted_category","confidence"]+[f"p_{i}" for i in range(7)]
    with (BC/"results/test_predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r,t,pr,ps in zip(rows,y,pred,prob):
            w.writerow(dict(path=r["path"],photo_group=r["photo_group"],age=r["age"],true_class=int(t),predicted_class=int(pr),
                            true_category=LABELS[t],predicted_category=LABELS[pr],confidence=float(ps.max()),**{f"p_{i}":float(ps[i]) for i in range(7)}))
    cm=confusion_matrix(y,pred,labels=list(range(7)));np.savetxt(BC/"results/confusion_counts.csv",cm,fmt="%d",delimiter=",")
    report=classification_report(y,pred,labels=list(range(7)),target_names=LABELS,output_dict=True,zero_division=0)
    write_json(BC/"results/classification_report.json",report)
    # Resample whole similarity groups, rather than correlated photo copies.
    group_indices=defaultdict(list)
    for i,r in enumerate(rows):group_indices[r["photo_group"]].append(i)
    groups=list(group_indices.values());rng=np.random.default_rng(2026);boot=[]
    for _ in range(500):
        idx=np.concatenate([groups[int(i)] for i in rng.integers(0,len(groups),len(groups))])
        boot.append((accuracy_score(y[idx],pred[idx]),f1_score(y[idx],pred[idx],labels=list(range(7)),average="macro",zero_division=0)))
    intervals=np.quantile(boot,[.025,.975],axis=0)
    train_rows=read_rows("train");majority=Counter(int(r["class_id"]) for r in train_rows).most_common(1)[0][0]
    majority_prob=np.zeros_like(prob);majority_prob[:,majority]=1
    summary=metrics(y,prob)
    summary["uncalibrated_metrics"]=metrics(y,uncalibrated_prob)
    summary["temperature_scaling"]=metadata.get("temperature_scaling")
    summary.update(evaluated_at_utc=datetime.now(timezone.utc).isoformat(),selected_experiment=selected["experiment"],
                   checkpoint_sha256=selected["checkpoint_sha256"],manifest_sha256=selected["experiment_manifest_sha256"],
                   inference_seconds_including_image_loading=seconds,
                   accuracy_ci95=intervals[:,0].tolist(),macro_f1_ci95=intervals[:,1].tolist(),
                   bootstrap="500 resamples by photo-similarity group; not person-level intervals",
                   majority_baseline={"class":int(majority),"category":LABELS[majority],"accuracy":float((y==majority).mean()),
                                      "macro_f1":f1_score(y,np.full_like(y,majority),average="macro",zero_division=0)},
                   class_counts=np.bincount(y,minlength=7).tolist(),confusion_matrix=cm.tolist(),
                   neighboring_fraction_among_errors=float((np.abs(pred-y)==1).sum()/max((pred!=y).sum(),1)),
                   predicted_distribution=np.bincount(pred,minlength=7).tolist())
    # Quality associations use training-derived cut points, not chosen on test outcomes.
    with (PROJECT/"results_final/audit.csv").open(encoding="utf-8-sig",newline="") as f:audit={r["path"]:r for r in csv.DictReader(f)}
    quality=[]
    for measure in ("laplacian_variance","gray_mean"):
        cuts=np.quantile([float(audit[r["path"]][measure]) for r in train_rows],[.25,.5,.75])
        values=np.array([float(audit[r["path"]][measure]) for r in rows]);bins=np.digitize(values,cuts)
        for q in range(4):
            mask=bins==q;quality.append(dict(measure=measure,quartile=q+1,cuts=cuts.tolist(),**metrics(y[mask],prob[mask])))
    write_json(BC/"results/quality_subgroups.json",quality)
    # Paired controlled degradation on 50 randomly chosen held-out images/class.
    rng=np.random.default_rng(123);idx=np.concatenate([rng.choice(np.flatnonzero(y==c),min(a.degradation_per_class,int((y==c).sum())),replace=False) for c in range(7)])
    images=[load_rgb(image_path(rows[int(i)])) for i in idx]
    degradation=[dict(condition="original_balanced_subset",**metrics(y[idx],prob[idx]))]
    for condition in ("gaussian_blur_radius_2","jpeg_quality_20","resolution_32"):
        transformed=[]
        for rgb in images:
            im=Image.fromarray(rgb)
            if condition.startswith("gaussian"):im=im.filter(ImageFilter.GaussianBlur(2))
            elif condition.startswith("jpeg"):
                stream=io.BytesIO();im.save(stream,format="JPEG",quality=20);stream.seek(0)
                with Image.open(stream) as compressed:im=compressed.convert("RGB").copy()
            else:im=im.resize((32,32),Image.Resampling.BILINEAR).resize((224,224),Image.Resampling.BILINEAR)
            transformed.append(np.asarray(im).copy())
        batches=[]
        with torch.inference_mode():
            for start in range(0,len(images),32):batches.append(model(to_tensor(transformed[start:start+32])).softmax(1).numpy())
        degradation.append(dict(condition=condition,**metrics(y[idx],np.concatenate(batches))))
        print(json.dumps({"degradation":degradation[-1]}),flush=True)
    write_json(BC/"results/controlled_quality.json",dict(seed=123,per_class=a.degradation_per_class,
                selected_paths=[rows[int(i)]["path"] for i in idx],results=degradation))
    # Classifier-only CPU latency; detection and GUI time excluded explicitly.
    torch.set_num_threads(4);x=to_tensor(images[:1]);latencies=[]
    with torch.inference_mode():
        for _ in range(3):model(x)
        for _ in range(20):
            t=time.perf_counter();model(x);latencies.append(time.perf_counter()-t)
    summary["classifier_latency_cpu_threads_4"]={"median_ms":float(np.median(latencies)*1000),"p95_ms":float(np.quantile(latencies,.95)*1000),"runs":20}
    summary["checkpoint_bytes"]=model_path.stat().st_size
    write_json(BC/"results/test_metrics.json",summary)
    print(json.dumps(summary,ensure_ascii=True,indent=2),flush=True)


if __name__=="__main__":main()
