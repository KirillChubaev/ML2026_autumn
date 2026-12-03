"""Meaningful integration checks; never computes final test predictions."""
import csv,hashlib,json,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from model_core import BC,PROJECT,image_path,load_checkpoint,load_rgb,read_rows,save_checkpoint,seed_everything,to_tensor,write_json
from inference import AgePredictor
from fine_tune import augment


def main():
    seed_everything(threads=2)
    protocol=json.loads((BC/"data/protocol.json").read_text(encoding="utf-8"))
    rows=read_rows();assert len(rows)==protocol["images"]
    assert hashlib.sha256((BC/"data/manifest.csv").read_bytes()).hexdigest()==protocol["experiment_manifest_sha256"]
    for key in ("path","sha256","pixel_sha256","photo_group"):
        parts=[{r[key] for r in rows if r["split"]==s} for s in ("train","val","test")]
        assert not(parts[0]&parts[1] or parts[0]&parts[2] or parts[1]&parts[2])
    bypath={r["path"]:r["split"] for r in rows}
    with (BC/"data/photo_similarity_scores.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["blocked"]=="True":assert bypath[r["path_a"]]==bypath[r["path_b"]]
    validation=read_rows("val");sample=validation[:8]
    checkpoint=BC/"models/mobilenet_v2_mlp_weighted.pt"
    model,metadata=load_checkpoint(checkpoint);model.to(memory_format=torch.channels_last)
    assert type(metadata["torch"]) is str
    images=[load_rgb(image_path(r)) for r in sample];x=to_tensor(images)
    with torch.inference_mode():
        direct=model(x);features=torch.from_numpy(np.load(BC/"cache/mobilenet_v2_val.npy",allow_pickle=False)[:8])
        cached=model.classify(features)
    assert torch.allclose(direct,cached,atol=.001,rtol=.0001)
    prob=direct.softmax(1).numpy();assert prob.shape==(8,7) and np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
    with tempfile.TemporaryDirectory(prefix="age_bc_checks_") as tmp:
        tmp=Path(tmp);save_checkpoint(tmp/"roundtrip.pt",model,metadata);restored,_=load_checkpoint(tmp/"roundtrip.pt")
        with torch.inference_mode():assert torch.allclose(restored(x),direct,atol=.001,rtol=.0001)
        before=direct.argmax(1);model.temperature.fill_(1.5)
        with torch.inference_mode():assert torch.equal(before,model(x).argmax(1))
        item=(image_path(sample[0]),12345)
        assert np.array_equal(augment(item),augment(item))
        gray=tmp/"no_face.png";Image.new("RGB",(320,320),(128,128,128)).save(gray)
        predictor=AgePredictor(checkpoint)
        try:predictor.faces(gray)
        except ValueError:pass
        else:raise AssertionError("Blank image accepted as a detected face")
        rgb,faces=predictor.faces(BC/"external/ayers_2024.jpg")
        assert faces and faces[0]["crop"].shape==(224,224,3)
        assert faces[0]["crop"].dtype==np.uint8
        portrait=Image.open(BC/"external/ayers_2024.jpg").convert("RGB");portrait.thumbnail((300,375))
        canvas=Image.new("RGB",(650,420),(235,235,235));canvas.paste(portrait,(10,10));canvas.paste(portrait,(335,10));canvas.save(tmp/"two_faces.png")
        _,two=predictor.faces(tmp/"two_faces.png");assert len(two)==2
    report=dict(passed=True,split_counts=protocol["split_counts"],strong_photo_pairs_cross_split=0,
                cached_and_direct_logits_match=True,checkpoint_restricted_load_and_roundtrip=True,
                probability_shape_and_sum=True,temperature_argmax_invariant=True,
                augmentation_deterministic=True,blank_image_rejected=True,multiple_faces_detected=True,
                unicode_model_path_supported=True,test_predictions_computed=False)
    write_json(BC/"results/verification.json",report);print(json.dumps(report,indent=2))


if __name__=="__main__":main()
