"""Russian desktop demonstration. Files and inference remain on this computer."""
import argparse,sys,threading,queue,os
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from PIL import Image,ImageTk,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
BC=Path(__file__).resolve().parents[1]
LABELS=["0–12","13–17","18–30","31–44","45–54","55–64","65+"]

BG="#f4f6f7";INK="#18303d";ACCENT="#326e72";MUTED="#627581"


class Demo:
    def __init__(self,root,initial_image=None,checkpoint=None,already_cropped=False):
        self.root=root;self.predictor=None;self.path=None;self.faces=[];self.events=queue.Queue();self.busy=False
        root.title("Возрастная категория по фотографии");root.geometry("1050x750");root.minsize(920,680);root.configure(bg=BG)
        style=ttk.Style();style.theme_use("clam")
        style.configure("TFrame",background=BG);style.configure("TLabel",background=BG,foreground=INK,font=("Segoe UI",11))
        style.configure("TButton",font=("Segoe UI",11),padding=(16,9))
        style.configure("TCheckbutton",background=BG,font=("Segoe UI",10))
        body=ttk.Frame(root,padding=28);body.pack(fill="both",expand=True)
        ttk.Label(body,text="Возрастная категория",font=("Segoe UI",24,"bold")).pack(anchor="w")
        ttk.Label(body,text="Загрузите фотографию и посмотрите оценки для семи возрастных групп.",foreground=MUTED).pack(anchor="w",pady=(4,20))
        controls=ttk.Frame(body);controls.pack(fill="x")
        self.open_button=ttk.Button(controls,text="Выбрать фотографию",command=self.choose);self.open_button.pack(side="left")
        self.cropped=tk.BooleanVar(value=already_cropped)
        self.crop_check=ttk.Checkbutton(controls,text="Это уже обрезанный кадр лица",variable=self.cropped,command=self.reload)
        self.crop_check.pack(side="left",padx=20)
        self.face_choice=ttk.Combobox(controls,state="readonly",width=12,values=[])
        self.face_choice.pack(side="right");self.face_choice.bind("<<ComboboxSelected>>",self.face_selected)
        self.filename=ttk.Label(body,text="Файл ещё не выбран",foreground=MUTED,font=("Segoe UI",9));self.filename.pack(anchor="w",pady=(8,14))
        content=ttk.Frame(body);content.pack(fill="both",expand=True);content.columnconfigure(0,weight=1);content.columnconfigure(1,weight=1)
        left=ttk.Frame(content);left.grid(row=0,column=0,sticky="nsew",padx=(0,22))
        self.photo=tk.Canvas(left,width=420,height=350,bg="white",highlightthickness=0);self.photo.pack(fill="both",expand=True)
        self.photo.create_text(210,160,text="Здесь появится фотография",fill=MUTED,font=("Segoe UI",13))
        self.crop_label=ttk.Label(left,text="Лицо выделяется автоматически",foreground=MUTED,font=("Segoe UI",9));self.crop_label.pack(anchor="w",pady=8)
        right=ttk.Frame(content);right.grid(row=0,column=1,sticky="nsew")
        ttk.Label(right,text="Предполагаемая категория",foreground=MUTED).pack(anchor="w")
        self.category=ttk.Label(right,text="—",font=("Segoe UI",30,"bold"));self.category.pack(anchor="w",pady=(4,5))
        self.confidence=ttk.Label(right,text="",foreground=MUTED);self.confidence.pack(anchor="w",pady=(0,16))
        self.bars=tk.Canvas(right,width=430,height=300,bg=BG,highlightthickness=0);self.bars.pack(fill="x")
        self.draw_bars(None)
        self.status=ttk.Label(body,text="Загружаю обученную модель…",foreground=MUTED,wraplength=950)
        self.status.pack(anchor="w",pady=(16,8))
        ttk.Label(body,text="Результат — оценка внешности по фотографии. Он не подтверждает настоящий возраст.\nДаже высокая оценка модели не гарантирует правильный ответ. Обработка выполняется локально.",
                  foreground=MUTED,font=("Segoe UI",9)).pack(anchor="w")
        self.initial_image=initial_image;self.checkpoint=checkpoint;self.open_button.state(["disabled"])
        threading.Thread(target=self.load_model,daemon=True).start();root.after(100,self.poll)

    def load_model(self):
        try:
            from inference import AgePredictor
            self.events.put(("model",AgePredictor(self.checkpoint)))
        except Exception as e:
            print(repr(e),file=sys.stderr,flush=True)
            self.events.put(("error","Не удалось загрузить модель. Проверьте, что папки models и scripts сохранены рядом с приложением."))

    def choose(self):
        path=filedialog.askopenfilename(title="Выберите фотографию",filetypes=[("Изображения","*.jpg *.jpeg *.png *.bmp *.webp"),("Все файлы","*.*")])
        if path:self.path=Path(path);self.reload()

    def reload(self):
        if self.path is None or self.predictor is None or self.busy:return
        self.busy=True;self.open_button.state(["disabled"]);self.crop_check.state(["disabled"]);self.filename.config(text=self.path.name)
        self.face_choice.config(state="disabled")
        self.status.config(text="Выделяю лицо и рассчитываю оценки…");cropped=self.cropped.get()
        def work():
            try:
                rgb,faces=self.predictor.faces(self.path,cropped)
                result=self.predictor.predict_face(faces[0]);self.events.put(("prediction",(rgb,faces,result)))
            except ValueError as e:self.events.put(("error",str(e)))
            except Exception as e:
                print(repr(e),file=sys.stderr,flush=True)
                self.events.put(("error","Не удалось прочитать фотографию. Выберите исправный файл JPG или PNG."))
        threading.Thread(target=work,daemon=True).start()

    def face_selected(self,event=None):
        if not self.faces:return
        index=self.face_choice.current()
        if index>=0:self.show_result(self.predictor.predict_face(self.faces[index]),index)

    def draw_bars(self,probabilities):
        self.bars.delete("all")
        for i,label in enumerate(LABELS):
            y=17+i*39;p=0 if probabilities is None else probabilities[label]
            self.bars.create_text(0,y,anchor="w",text=label+" лет",font=("Segoe UI",10),fill=INK)
            self.bars.create_rectangle(80,y-9,350,y+9,fill="#e2e8eb",outline="")
            if p>0:self.bars.create_rectangle(80,y-9,80+270*p,y+9,fill=ACCENT,outline="")
            self.bars.create_text(415,y,anchor="e",text="—" if probabilities is None else f"{100*p:.1f}%",font=("Segoe UI",10),fill=INK)

    def show_result(self,result,index=0):
        self.category.config(text=result["category"]+" лет")
        self.confidence.config(text=f"Оценка модели: {100*result['confidence']:.1f}%")
        self.draw_bars(result["probabilities"])
        image=Image.fromarray(self.rgb.copy());draw=ImageDraw.Draw(image)
        box=self.faces[index]["box"];x,y,w,h=box
        draw.rectangle((x,y,x+w,y+h),outline="#2b7774",width=max(2,image.width//200))
        image.thumbnail((420,350),Image.Resampling.LANCZOS);self.image_tk=ImageTk.PhotoImage(image)
        self.photo.delete("all");self.photo.create_image(210,175,image=self.image_tk)
        self.crop_label.config(text=f"Найдено лиц: {len(self.faces)}. Показан результат для лица {index+1}.")
        self.status.config(text=f"Готово. Следующая по оценке категория: {result['second_category']} лет. Можно выбрать другую фотографию.")

    def poll(self):
        try:
            while True:
                kind,payload=self.events.get_nowait()
                if kind=="model":
                    self.predictor=payload;self.open_button.state(["!disabled"])
                    self.status.config(text="Модель готова. Выберите фотографию.")
                    if self.initial_image:self.path=Path(self.initial_image);self.reload()
                elif kind=="prediction":
                    self.rgb,self.faces,result=payload;self.busy=False;self.open_button.state(["!disabled"]);self.crop_check.state(["!disabled"])
                    self.face_choice.config(state="readonly",values=[f"Лицо {i+1}" for i in range(len(self.faces))]);self.face_choice.current(0)
                    self.show_result(result)
                elif kind=="error":
                    self.busy=False;self.open_button.state(["!disabled"]);self.crop_check.state(["!disabled"])
                    self.faces=[];self.face_choice.config(state="disabled",values=[])
                    if self.predictor is None:self.open_button.state(["disabled"])
                    self.photo.delete("all");self.photo.create_text(210,160,text="Выберите другую фотографию",fill=MUTED,font=("Segoe UI",13))
                    self.category.config(text="—");self.confidence.config(text="");self.draw_bars(None)
                    self.status.config(text=payload)
        except queue.Empty:pass
        self.root.after(100,self.poll)


def main():
    p=argparse.ArgumentParser();p.add_argument("--image");p.add_argument("--checkpoint");p.add_argument("--already-cropped",action="store_true");a=p.parse_args()
    try:root=tk.Tk()
    except tk.TclError:
        os.environ["TCL_LIBRARY"]=str(BC/"runtime/tcl/tcl8.6")
        os.environ["TK_LIBRARY"]=str(BC/"runtime/tcl/tk8.6")
        root=tk.Tk()
    Demo(root,a.image,a.checkpoint,a.already_cropped);root.mainloop()


if __name__=="__main__":main()
