"""Publication-ready figures from real logged training and held-out predictions."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from model_core import BC,LABELS,image_path,read_rows

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":180})
COLORS=["#326e72","#ad8851","#5d6e91","#8d5770","#72864b","#935c40","#3a5261"]


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def main():
    out=BC/"results/figures";out.mkdir(exist_ok=True)
    selected=json.loads((BC/"results/selected_model.json").read_text(encoding="utf-8"))
    experiments=[json.loads(p.read_text(encoding="utf-8")) for p in (BC/"results/experiments").glob("*/metrics.json")]
    # Keep both the final winner and the best frozen baseline for each CNN.
    choices=[]
    for architecture in ("mobilenet_v2","resnet18"):
        eligible=[r for r in experiments if r["architecture"]==architecture and r["backbone_frozen"]]
        choices.append(max(eligible,key=lambda r:r["validation"]["macro_f1"]))
    fig,axes=plt.subplots(3,1,figsize=(8,8.2))
    for r,color in zip(choices,COLORS):
        history=read(BC/"results/experiments"/r["experiment"]/"history.csv");epochs=[int(x["epoch"]) for x in history]
        for ax,train_key,val_key,ylabel in zip(axes,("train_loss","train_accuracy","train_macro_f1"),("val_loss","val_accuracy","val_macro_f1"),
                                               ("Cross entropy","Accuracy","Macro F1")):
            ax.plot(epochs,[float(x[train_key]) for x in history],"--",color=color,label=r["architecture"]+" train")
            ax.plot(epochs,[float(x[val_key]) for x in history],color=color,label=r["architecture"]+" val")
            ax.set(xlabel="Эпоха",ylabel=ylabel)
    axes[0].legend(frameon=False,fontsize=9,ncol=2);fig.tight_layout();fig.savefig(out/"training_curves.png");plt.close(fig)
    if not selected["metadata"]["backbone_frozen"]:
        h=read(BC/"results/experiments"/selected["experiment"]/"history.csv")
        fig,axes=plt.subplots(1,2,figsize=(10,3.6));epochs=[int(x["epoch"]) for x in h]
        for ax,key,ylabel in zip(axes,("loss","accuracy"),("Cross entropy","Accuracy")):
            ax.plot(epochs,[float(x["train_"+key]) for x in h],"o--",label="train с аугментацией",color=COLORS[0])
            ax.plot(epochs,[float(x["val_"+key]) for x in h],"o-",label="val",color=COLORS[1]);ax.set(xlabel="Эпоха дообучения",ylabel=ylabel);ax.set_xticks(epochs)
        axes[0].legend(frameon=False);fig.tight_layout();fig.savefig(out/"fine_tuning_curves.png");plt.close(fig)
    comparison=sorted(experiments,key=lambda r:r["validation"]["macro_f1"])
    fig,ax=plt.subplots(figsize=(9,4.5))
    def display_name(r):
        arch="MobileNetV2" if r["architecture"]=="mobilenet_v2" else "ResNet18"
        head="MLP" if r["head_type"]=="mlp" else "Linear"
        suffix="дообучение" if not r["backbone_frozen"] else "с весами" if r["class_weighted"] else "без весов"
        return f"{arch} {head} {suffix}"
    names=[display_name(r) for r in comparison]
    values=[r["validation"]["macro_f1"] for r in comparison]
    bars=ax.barh(names,values,color=[COLORS[0] if r["experiment"]==selected["experiment"] else "#b3c2c9" for r in comparison])
    for bar,v in zip(bars,values):ax.text(v+.004,bar.get_y()+bar.get_height()/2,f"{v:.3f}",va="center")
    ax.set(xlabel="Macro F1 на валидационной выборке",xlim=(0,max(values)*1.13));fig.tight_layout();fig.savefig(out/"model_comparison.png");plt.close(fig)
    result=json.loads((BC/"results/test_metrics.json").read_text(encoding="utf-8"))
    predictions_np=np.load(BC/"results/test_predictions.npz",allow_pickle=False)
    fig,ax=plt.subplots(figsize=(6,4.4));truth=predictions_np["truth"]
    ax.plot([0,1],[0,1],"--",color="#a4afb4",label="Идеальное соответствие")
    for key,label,color in (("uncalibrated_probabilities","До настройки",COLORS[1]),("probabilities","После настройки",COLORS[0])):
        probs=predictions_np[key];confidence=probs.max(1);correct=probs.argmax(1)==truth;xx=[];yy=[]
        for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
            mask=(confidence>=lo)&(confidence<(hi if hi<1 else 1.00001))
            if mask.any():xx.append(confidence[mask].mean());yy.append(correct[mask].mean())
        ax.plot(xx,yy,"o-",label=label,color=color,markersize=4)
    ax.set(xlabel="Средняя уверенность в интервале",ylabel="Доля правильных ответов",xlim=(0,1),ylim=(0,1))
    ax.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(out/"calibration.png");plt.close(fig)
    cm=np.array(result["confusion_matrix"])
    for normalized,filename in ((False,"confusion_counts.png"),(True,"confusion_normalized.png")):
        values=cm/cm.sum(1,keepdims=True) if normalized else cm
        fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(values,cmap="Blues",vmin=0,vmax=1 if normalized else None)
        for i in range(7):
            for j in range(7):ax.text(j,i,f"{100*values[i,j]:.1f}%" if normalized else str(values[i,j]),ha="center",va="center",color="white" if values[i,j]>values.max()*.55 else "black",fontsize=9)
        ax.set(xticks=range(7),yticks=range(7),xticklabels=LABELS,yticklabels=LABELS,xlabel="Предсказанная категория",ylabel="Категория по метке")
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04);fig.tight_layout();fig.savefig(out/filename);plt.close(fig)
    report=json.loads((BC/"results/classification_report.json").read_text(encoding="utf-8"))
    fig,ax=plt.subplots(figsize=(9,3.7));x=np.arange(7)
    for i,(metric,color) in enumerate(zip(("precision","recall","f1-score"),COLORS)):
        ax.bar(x+(i-1)*.25,[report[label][metric] for label in LABELS],width=.25,label=metric,color=color)
    ax.set(xticks=x,xticklabels=LABELS,ylim=(0,1),xlabel="Возрастная категория",ylabel="Значение метрики");ax.legend(frameon=False,ncol=3)
    fig.tight_layout();fig.savefig(out/"class_metrics.png");plt.close(fig)
    quality=json.loads((BC/"results/controlled_quality.json").read_text(encoding="utf-8"))["results"]
    fig,ax=plt.subplots(figsize=(8,3.7));names=["Исходные","Размытие σ≈2","JPEG quality 20","Размер 32 × 32"]
    values=[r["macro_f1"] for r in quality];bars=ax.bar(names,values,color=COLORS[:4])
    for bar,v in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,v+.01,f"{v:.3f}",ha="center")
    ax.set(ylabel="Macro F1",ylim=(0,max(values)*1.2));fig.tight_layout();fig.savefig(out/"controlled_quality.png");plt.close(fig)
    # Deterministic highest-confidence examples show successes and strong errors.
    predictions=read(BC/"results/test_predictions.csv");by_path={r["path"]:r for r in read_rows("test")}
    try:font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",17)
    except OSError:font=ImageFont.truetype("DejaVuSans.ttf",17)
    for correct,filename in ((True,"correct_examples.png"),(False,"incorrect_examples.png")):
        chosen=[]
        for c in range(7):
            members=[r for r in predictions if int(r["true_class"])==c and (r["true_class"]==r["predicted_class"])==correct]
            members.sort(key=lambda r:(-float(r["confidence"]),r["path"]))
            if members:chosen.append(members[0])
        canvas=Image.new("RGB",(1400,300),"white");draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(chosen):
            with Image.open(image_path(by_path[r["path"]])) as im:canvas.paste(im.convert("RGB").resize((190,190)),(i*200+5,5))
            draw.multiline_text((i*200+5,200),f"Метка {r['true_category']}\nМодель {r['predicted_category']}\nОценка {100*float(r['confidence']):.1f}%",font=font,fill="black",spacing=3)
        canvas.save(out/filename)
        subset=[r for r in chosen if int(r["true_class"]) in (0,1,2,6)]
        report_canvas=Image.new("RGB",(840,290),"white");report_draw=ImageDraw.Draw(report_canvas)
        for i,r in enumerate(subset):
            with Image.open(image_path(by_path[r["path"]])) as im:report_canvas.paste(im.convert("RGB").resize((200,200)),(i*210+5,4))
            report_draw.multiline_text((i*210+5,211),f"Метка {r['true_category']}\nМодель {r['predicted_category']}\nОценка {100*float(r['confidence']):.1f}%",font=font,fill="black",spacing=2)
        report_canvas.save(out/("correct_report.png" if correct else "incorrect_report.png"))
        with (out/filename.replace(".png",".json")).open("w",encoding="utf-8") as f:json.dump(chosen,f,ensure_ascii=False,indent=2)
    fig,ax=plt.subplots(figsize=(11,2.1));ax.set_axis_off()
    boxes=[("RGB\n224 × 224",.02,.16),(selected["metadata"]["architecture"]+"\nCNN признаки",.24,.23),("Нормализация\nпризнаков по train",.54,.21),("Классификатор\nsoftmax(logits / T)",.81,.18)]
    for label,left,width in boxes:
        rect=plt.Rectangle((left,.30),width,.42,facecolor="#e3ecef",edgecolor="#326e72",lw=1.2);ax.add_patch(rect)
        ax.text(left+width/2,.51,label,ha="center",va="center",fontsize=10)
    for x1,x2 in ((.18,.24),(.47,.54),(.75,.81)):ax.annotate("",xy=(x2,.51),xytext=(x1,.51),arrowprops=dict(arrowstyle="->",color="#326e72"))
    fig.tight_layout();fig.savefig(out/"model_pipeline.png");plt.close(fig)
    if (BC/"results/external_predictions.json").exists():
        external=json.loads((BC/"results/external_predictions.json").read_text(encoding="utf-8"))[0]
        fig,(left,right)=plt.subplots(1,2,figsize=(10,3.8),gridspec_kw={"width_ratios":[1,1.3]})
        with Image.open(BC/"external"/(external["id"]+"_face.png")) as im:left.imshow(im)
        left.set_axis_off();left.set_title("Подготовленное лицо",fontsize=11)
        values=[external["probabilities"][label] for label in LABELS]
        bars=right.barh(LABELS,values,color=[COLORS[0] if i==external["class_id"] else "#b3c2c9" for i in range(7)])
        for bar,value in zip(bars,values):right.text(value+.015,bar.get_y()+bar.get_height()/2,f"{100*value:.1f}%",va="center",fontsize=9)
        right.invert_yaxis();right.set(xlim=(0,1.15),xlabel="Оценка модели")
        right.set_title("Категория "+external["category"]+" лет",fontsize=12)
        fig.tight_layout();fig.savefig(out/"demo_prediction.png");plt.close(fig)
    print("Figures created from recorded experiments and test predictions",flush=True)


if __name__=="__main__":main()
