"""Download attributed NASA examples newer than UTKFace and a face detector."""
import hashlib,json,urllib.request
from pathlib import Path
from model_core import BC,write_json

EXAMPLES=[
    dict(id="ayers_2024",name="Nichole Ayers",photo_date="2024-02-08",expected_class=3,
         expected_sha256="8bb60a9f1004d495f2c5eee8a4b3073efecff31ec6a1370ed9ce0b2bc131562a",
         age_note="NASA reported age 32 on 2021-12-06; 2024 portrait falls in 31–44. EXIF description has a conflicting 2022 year, also within 31–44.",
         page="https://commons.wikimedia.org/wiki/File:NASA_Astronaut_Nichole_Ayers_(jsc2024e013656).jpg",
         url="https://upload.wikimedia.org/wikipedia/commons/7/75/NASA_Astronaut_Nichole_Ayers_%28jsc2024e013656%29.jpg",
         age_source="https://www.nasa.gov/news-release/nasa-selects-new-astronaut-recruits-to-train-for-future-missions/",
         credit="NASA / Josh Valcarcel"),
    dict(id="koch_2023",name="Christina Koch",photo_date="2023-03-29",expected_class=3,
         expected_sha256="83df50feb1efe4867db27be3238ee0de0f8bdc2635f47c289d501e086ec1f1d1",
         age_note="Born 1979-01-29; age 44 at photo date, category 31–44. Do not use current age.",
         page="https://commons.wikimedia.org/wiki/File:Christina_Koch_Artemis_2_Crew_Portrait.jpg",
         url="https://upload.wikimedia.org/wikipedia/commons/c/cc/Christina_Koch_Artemis_2_Crew_Portrait.jpg",
         age_source="https://www.fpa.es/en/princess-of-asturias-awards/laureates/2026-christina-koch/?texto=trayectoria",
         credit="NASA / Josh Valcarcel; portrait cropped from Artemis II crew photograph"),
    dict(id="pettit_2024",name="Don Pettit",photo_date="2024-09-10",expected_class=6,
         expected_sha256="da76480b31de2664e8d5a399072a5242cbca56a75654e96d89620f6a785189c3",
         age_note="NASA records 70th birthday on 2025-04-20; age 69 on 2024-09-10, category 65+.",
         page="https://commons.wikimedia.org/wiki/File:Don_Pettit_2024_(portrait_crop).jpg",
         url="https://upload.wikimedia.org/wikipedia/commons/1/10/Don_Pettit_2024_%28portrait_crop%29.jpg",
         age_source="https://www.nasa.gov/news-release/nasa-astronaut-don-pettit-to-discuss-seven-month-space-mission/",
         credit="NASA / Bill Ingalls; portrait cropped from NHQ202409100027")
]


def get(url):
    req=urllib.request.Request(url,headers={"User-Agent":"AgeCategoryResearch/1.0 (educational image evaluation)"})
    with urllib.request.urlopen(req,timeout=90) as r:return r.read()


def main():
    for directory in ("models","sources"):(BC/directory).mkdir(exist_ok=True)
    folder=BC/"external";folder.mkdir(exist_ok=True)
    for row in EXAMPLES:
        path=folder/(row["id"]+".jpg")
        if not path.exists():path.write_bytes(get(row["url"]))
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row["expected_sha256"]:
            raise ValueError(f"External source changed: {row['id']}")
        row.update(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   image_terms="NASA / PD-USGov-NASA on source file page; credit retained; no endorsement implied",
                   used_for_training=False,used_for_model_selection=False,
                   newer_than_utkface_collection=True)
        print(json.dumps({"downloaded":row["id"],"bytes":path.stat().st_size}),flush=True)
    write_json(folder/"sources.json",EXAMPLES)
    commit="f12e12798e8314f7c074a6656816c048dcc95b7a"
    model_url=f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{commit}/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    model=BC/"models/face_detection_yunet_2023mar.onnx"
    if not model.exists():model.write_bytes(get(model_url))
    if hashlib.sha256(model.read_bytes()).hexdigest()!="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4":
        raise ValueError("Detector model SHA256 mismatch")
    license_url=f"https://raw.githubusercontent.com/opencv/opencv_zoo/{commit}/models/face_detection_yunet/LICENSE"
    (BC/"models/YUNET_LICENSE.txt").write_bytes(get(license_url))
    write_json(BC/"sources/detector.json",dict(commit=commit,url=model_url,license_url=license_url,
              sha256=hashlib.sha256(model.read_bytes()).hexdigest(),bytes=model.stat().st_size))
    print("Face detector downloaded",flush=True)


if __name__=="__main__":main()
