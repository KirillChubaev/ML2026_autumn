"""Local face detection, eye rotation and age-category prediction; no uploads."""
import argparse,json,math,time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageOps
import torch
from model_core import BC,LABELS,load_checkpoint,predict_arrays,seed_everything


class AgePredictor:
    def __init__(self,checkpoint=None):
        seed_everything(threads=4)
        self.model,self.metadata=load_checkpoint(checkpoint or BC/"models/best_age_model.pt")
        self.model=self.model.to(memory_format=torch.channels_last)
        cv2.setNumThreads(1)
        # OpenCV's filename overload does not reliably read Cyrillic paths on
        # Windows. Python reads the model bytes, then OpenCV takes the buffer.
        model_bytes=np.frombuffer((BC/"models/face_detection_yunet_2023mar.onnx").read_bytes(),dtype=np.uint8)
        self.detector=cv2.FaceDetectorYN.create("onnx",model_bytes,np.empty(0,dtype=np.uint8),(320,320),.85,.3,5000)

    def faces(self,path,already_cropped=False):
        with Image.open(path) as im:
            rgb=ImageOps.exif_transpose(im).convert("RGB")
            rgb.thumbnail((1280,1280),Image.Resampling.LANCZOS)
            rgb=np.asarray(rgb).copy()
        if already_cropped:
            crop=np.asarray(Image.fromarray(rgb).resize((224,224),Image.Resampling.BILINEAR))
            return rgb,[dict(crop=crop,box=[0,0,rgb.shape[1],rgb.shape[0]],detector_score=None,rotation_degrees=0)]
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);height,width=rgb.shape[:2]
        self.detector.setInputSize((width,height));_,detections=self.detector.detect(bgr)
        if detections is None or not len(detections):
            raise ValueError("Лицо не найдено. Выберите другой снимок или включите режим готового кадра лица.")
        result=[]
        for face in sorted(detections,key=lambda f:float(f[2]*f[3]),reverse=True):
            x,y,w,h=map(float,face[:4]);center=(x+w/2,y+h/2)
            eyes=sorted([face[4:6],face[6:8]],key=lambda point:point[0])
            angle=math.degrees(math.atan2(float(eyes[1][1]-eyes[0][1]),float(eyes[1][0]-eyes[0][0])))
            rotation=cv2.getRotationMatrix2D(center,angle,1)
            aligned=cv2.warpAffine(rgb,rotation,(width,height),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            side=max(w,h)*1.05
            square=cv2.getRectSubPix(aligned,(max(1,round(side)),max(1,round(side))),center)
            crop=np.asarray(Image.fromarray(square).resize((224,224),Image.Resampling.BILINEAR))
            result.append(dict(crop=crop,box=[x,y,w,h],detector_score=float(face[-1]),rotation_degrees=angle))
        return rgb,result

    def predict_face(self,face):
        t=time.perf_counter();probabilities=predict_arrays(self.model,[face["crop"]])[0]
        order=probabilities.argsort()[::-1]
        return dict(class_id=int(order[0]),category=LABELS[int(order[0])],
                    probabilities={LABELS[i]:float(probabilities[i]) for i in range(7)},
                    confidence=float(probabilities[order[0]]),second_category=LABELS[int(order[1])],
                    elapsed_seconds=time.perf_counter()-t,
                    note=("Temperature fitted on validation only; scores do not guarantee true age." if self.metadata.get("temperature_scaling") else "Softmax scores do not guarantee true age; not calibrated."))


def main():
    p=argparse.ArgumentParser();p.add_argument("image",type=Path);p.add_argument("--already-cropped",action="store_true")
    p.add_argument("--face-index",type=int,default=0);p.add_argument("--save-crop",type=Path);a=p.parse_args()
    predictor=AgePredictor();_,faces=predictor.faces(a.image,a.already_cropped)
    if not 0<=a.face_index<len(faces):p.error("face index is out of range")
    result=predictor.predict_face(faces[a.face_index]);result["faces_detected"]=len(faces)
    if a.save_crop:Image.fromarray(faces[a.face_index]["crop"]).save(a.save_crop)
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=="__main__":main()
