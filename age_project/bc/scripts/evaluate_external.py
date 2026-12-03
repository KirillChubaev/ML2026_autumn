"""Demonstrate the frozen winner on three sourced post-2017 NASA photographs."""
import csv,hashlib,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from inference import AgePredictor
from model_core import BC,PROJECT,LABELS,write_json


def main():
    if not (BC/"results/selected_model.json").exists():raise ValueError("Freeze model selection first")
    predictor=AgePredictor();records=json.loads((BC/"external/sources.json").read_text(encoding="utf-8"))
    with (PROJECT/"results_final/audit.csv").open(encoding="utf-8-sig",newline="") as f:audit=list(csv.DictReader(f))
    hashes={r["sha256"] for r in audit}
    raw_dhash=[(r["path"],int(r["dhash"],16)) for r in audit if r.get("dhash")]
    results=[]
    for r in records:
        path=BC/"external"/r["file"];assert hashlib.sha256(path.read_bytes()).hexdigest()==r["sha256"]
        assert r["sha256"] not in hashes
        rgb,faces=predictor.faces(path);face=faces[0];prediction=predictor.predict_face(face)
        crop=Image.fromarray(face["crop"]);crop.save(BC/"external"/(r["id"]+"_face.png"))
        a=np.asarray(crop.convert("L").resize((9,8),Image.Resampling.LANCZOS));h=int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]).tobytes(),"big")
        nearest_path,distance=min(((name,(h^other).bit_count()) for name,other in raw_dhash),key=lambda x:x[1])
        result={**r,**prediction,"expected_category":LABELS[r["expected_class"]],"correct":prediction["class_id"]==r["expected_class"],
                "faces_detected":len(faces),"detector_score":face["detector_score"],"face_box":face["box"],
                "file_sha256_absent_from_utkface":True,"minimum_dhash_distance_to_utkface_crop":distance,
                "nearest_dhash_path_diagnostic_only":nearest_path,
                "novelty_limit":"Photo dates are later than original UTKFace collection. Hashes rule out identical files, not repeated persons."}
        results.append(result);print(json.dumps(result,ensure_ascii=True),flush=True)
    write_json(BC/"results/external_predictions.json",results)
    try:font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",20)
    except OSError:font=ImageFont.truetype("DejaVuSans.ttf",20)
    sheet=Image.new("RGB",(900,410),"white");draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(results):
        crop=Image.open(BC/"external"/(r["id"]+"_face.png")).resize((280,280));sheet.paste(crop,(i*300+10,5))
        text=f"{r['name']}\nМетка {r['expected_category']} лет\nМодель {r['category']} лет\nОценка {100*r['confidence']:.1f}%"
        draw.multiline_text((i*300+10,290),text,font=font,fill="black",spacing=3)
    sheet.save(BC/"results/external_examples.png")


if __name__=="__main__":main()
