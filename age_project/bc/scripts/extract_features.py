"""Extract fixed ImageNet features. Test requires a recorded model selection."""
import argparse,hashlib,json,time
import numpy as np
import torch
from model_core import AgeNet,BC,image_batches,read_rows,seed_everything,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument("--architecture",choices=["resnet18","mobilenet_v2"],required=True)
    p.add_argument("--split",choices=["train","val","test"],required=True)
    p.add_argument("--flip",action="store_true");p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--threads",type=int,default=4);a=p.parse_args()
    if a.flip and a.split!="train":p.error("Only training augmentation is permitted")
    if a.split=="test" and not (BC/"results/selected_model.json").exists():p.error("Select model on validation first")
    seed_everything(threads=a.threads)
    name=f"{a.architecture}_{a.split}"+("_flip" if a.flip else "")
    output=BC/"cache"/(name+".npy");metadata_path=output.with_suffix(".json")
    if output.exists():raise ValueError("Feature file already exists; preserve recorded results")
    rows=read_rows(a.split);m=AgeNet(a.architecture,pretrained=True).eval().to(memory_format=torch.channels_last)
    result=np.lib.format.open_memmap(output,mode="w+",dtype=np.float32,shape=(len(rows),m.dim))
    t=time.perf_counter()
    with torch.inference_mode():
        for start,x in image_batches(rows,a.batch_size,flip=a.flip):
            features=m.features(x).numpy();result[start:start+len(features)]=features
            done=start+len(features)
            if start==0 or done%512<a.batch_size or done==len(rows):
                elapsed=time.perf_counter()-t
                print(json.dumps({"job":name,"done":done,"total":len(rows),"elapsed_seconds":round(elapsed,1),"images_per_second":round(done/elapsed,2)}),flush=True)
    result.flush();del result
    metadata={"architecture":a.architecture,"pretrained_weights":m.pretrained_weights,"split":a.split,"flip":a.flip,
              "shape":[len(rows),m.dim],"manifest_sha256":hashlib.sha256((BC/"data/manifest.csv").read_bytes()).hexdigest(),
              "rows_sha256":hashlib.sha256("\n".join(r["path"] for r in rows).encode()).hexdigest(),
              "elapsed_seconds":time.perf_counter()-t,"torch":torch.__version__,"threads":a.threads}
    write_json(metadata_path,metadata)
    # Keep downloaded ImageNet backbone separate from trained classifiers.
    backbone=BC/"cache"/(a.architecture+"_imagenet.pt")
    if not backbone.exists():torch.save(m.backbone.state_dict(),backbone)
    print(json.dumps(metadata),flush=True)


if __name__=="__main__":main()
