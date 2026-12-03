"""Build the Russian B/C report exclusively from completed experiments."""
import csv,json
from datetime import datetime,timezone
from pathlib import Path
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BC=Path(__file__).resolve().parents[1]
R=BC/"results";F=R/"figures"
read=lambda path:json.loads(path.read_text(encoding="utf-8"))
selection=read(R/"selected_model.json");meta=selection["metadata"]
test=read(R/"test_metrics.json");protocol=read(BC/"data/protocol.json")
calibration=read(R/"calibration.json");classes=read(R/"classification_report.json")
external=read(R/"external_predictions.json");quality=read(R/"controlled_quality.json")
experiments=[read(p) for p in (R/"experiments").glob("*/metrics.json")]
LABELS=["0–12","13–17","18–30","31–44","45–54","55–64","65+"]
DOC=Document();section=DOC.sections[0]
section.page_width=Cm(21);section.page_height=Cm(29.7)
section.top_margin=Cm(1.7);section.bottom_margin=Cm(1.7);section.left_margin=Cm(2);section.right_margin=Cm(2)
section.footer_distance=Cm(.7)
for name in ("Normal","Title","Subtitle","Heading 1","Heading 2","Heading 3","Caption"):
    st=DOC.styles[name];st.font.name="Arial";st.font.color.rgb=RGBColor(0,0,0)
DOC.styles["Normal"].font.size=Pt(10.5);DOC.styles["Normal"].paragraph_format.line_spacing=1.1
DOC.styles["Normal"].paragraph_format.space_after=Pt(6)
DOC.styles["Title"].font.size=Pt(22);DOC.styles["Heading 1"].font.size=Pt(15)
DOC.styles["Heading 2"].font.size=Pt(12);DOC.styles["Caption"].font.size=Pt(9)
for name,size in (("Source Code",8),("Source Blank",4)):
    st=DOC.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH);st.base_style=DOC.styles["Normal"]
    st.font.name="Consolas";st.font.size=Pt(size);st.paragraph_format.space_after=Pt(0);st.paragraph_format.line_spacing=1
footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
field=OxmlElement("w:fldSimple");field.set(qn("w:instr"),"PAGE");footer._p.append(field)


def p(text,style=None):return DOC.add_paragraph(text,style)
def h(text):return DOC.add_heading(text,1)
def page(title):DOC.add_page_break();h(title)
def n(value):return f"{value:,}".replace(","," ")
def d(value,digits=3):return f"{value:.{digits}f}".replace(".",",")
def pct(value,digits=1):return d(100*value,digits)+"%"
def pic(name,width=17,caption=None,folder=F):
    paragraph=p("");paragraph.paragraph_format.space_after=Pt(3)
    shape=paragraph.add_run().add_picture(str(folder/name),width=Cm(width))
    if caption:shape._inline.docPr.set("descr",caption);p(caption,"Caption")


def table(headers,rows,widths,size=9,padding=60):
    t=DOC.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for col,w in zip(t.columns,widths):col.width=Cm(w)
    for cell,text in zip(t.rows[0].cells,headers):cell.text=str(text)
    for values in rows:
        for cell,text in zip(t.add_row().cells,values):cell.text=str(text)
    for i,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement("w:cantSplit"))
        if i==0:trpr.append(OxmlElement("w:tblHeader"))
        for j,cell in enumerate(row.cells):
            cell.width=Cm(widths[j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr=cell._tc.get_or_add_tcPr();borders=OxmlElement("w:tcBorders")
            for edge in ("top","left","bottom","right"):
                e=OxmlElement("w:"+edge);e.set(qn("w:val"),"single");e.set(qn("w:sz"),"4");e.set(qn("w:color"),"D9D9D9");borders.append(e)
            pr.append(borders);shade=OxmlElement("w:shd");shade.set(qn("w:fill"),"DCE7ED" if i==0 else "F4F7F9" if i%2==0 else "FFFFFF");pr.append(shade)
            margins=OxmlElement("w:tcMar")
            for edge in ("top","bottom","left","right"):
                e=OxmlElement("w:"+edge);e.set(qn("w:w"),str(padding) if edge in ("top","bottom") else "80");e.set(qn("w:type"),"dxa");margins.append(e)
            pr.append(margins)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after=Pt(0);paragraph.paragraph_format.line_spacing=1
                for run in paragraph.runs:run.font.size=Pt(size);run.bold=i==0
    return t


def code(text):
    for line in text.rstrip().splitlines():
        paragraph=p("","Source Code" if line else "Source Blank")
        paragraph.paragraph_format.keep_together=True
        wrap=OxmlElement("w:wordWrap");wrap.set(qn("w:val"),"1");paragraph._p.get_or_add_pPr().append(wrap)
        run=paragraph.add_run(line.expandtabs(4) if line else " ");run.font.name="Consolas";run.font.size=Pt(8 if line else 4)


p("Обучение и проверка модели определения возрастной категории","Title")
p("Части Б и С проекта по машинному обучению","Subtitle")
p("Кирилл  •  2 декабря 2026 года")
h("Итог выполненной работы")
p(f"Реально обучены и сравнены две архитектуры: ResNet18 и MobileNetV2. Для каждой проверены три классификатора на фиксированных признаках ImageNet. Дополнительно выполнено дообучение последнего блока ResNet18 с аугментацией изображений. Итоговый вариант выбран по macro F1 валидационной выборки, затем зафиксирован и проверен на {n(test['n'])} отложенных изображениях.")
table(["Показатель","Результат"],[
    ("Итоговая модель",meta["experiment"]),
    ("Точность на test",pct(test["accuracy"],2)),
    ("Macro F1 на test",d(test["macro_f1"])),
    ("Balanced accuracy на test",pct(test["balanced_accuracy"],2)),
    ("Простой baseline по частому классу",pct(test["majority_baseline"]["accuracy"],2)+" accuracy"),
    ("Обучение / валидация / тест","16 036 / 3 438 / 3 435 изображений"),
    ("Выход модели","Семь вероятностей для категорий 0–12, 13–17, 18–30, 31–44, 45–54, 55–64, 65+")
],[6.3,10.7],9.5)
p("Переданы обученные веса, исходный код, журналы обучения, метрики, матрицы ошибок, примеры правильных и ошибочных ответов и локальная демонстрация с выбором фотографии. Отдельно проверена работа на трёх новых снимках NASA.")
p("Ограничения сохраняются: возрастные метки UTKFace могут быть неточными; надёжных ID людей нет; разделение по личностям не гарантируется. Результат является учебным исследованием на данном наборе, а не подтверждением настоящего возраста человека.")

page("Подходы и выбор архитектуры")
p("Собственная CNN с обучением с нуля позволяет полностью контролировать архитектуру, но требует достаточного количества размеченных данных и вычислений. В данном проекте выбран перенос обучения: начальные визуальные признаки берутся из ImageNet, а классификатор обучается для семи возрастных категорий [1–4].")
p("ResNet использует остаточные связи, которые облегчают обучение глубоких сетей. MobileNetV2 использует инвертированные остаточные блоки и разделённые свёртки, уменьшая число операций. Это две практические архитектуры из исходного задания, с разным размером представления и вычислительной стоимостью [1, 2].")
p("Работы по оценке возраста, например DEX, используют CNN и классификацию отдельных возрастов с последующим вычислением ожидаемого значения. Здесь задача иная: семь интервалов, поэтому последний слой имеет семь выходов и не предсказывает возраст до года [3].")
baseline_best={arch:max((r for r in experiments if r["architecture"]==arch and r["backbone_frozen"]),key=lambda r:r["validation"]["macro_f1"]) for arch in ("mobilenet_v2","resnet18")}
table(["Архитектура","Начальные веса","Признаков","Лучший val macro F1"],[
    ("MobileNetV2","ImageNet1K V2",1280,d(baseline_best["mobilenet_v2"]["validation"]["macro_f1"])),
    ("ResNet18","ImageNet1K V1",512,d(baseline_best["resnet18"]["validation"]["macro_f1"]))
],[3.6,5.4,2.4,5.6],9)
pic("model_pipeline.png",caption="Рисунок 1 Структура итоговой модели")
p("После CNN признаки стандартизируются средними и стандартными отклонениями, вычисленными только по train. Классификатор — линейный слой либо MLP: 128 нейронов, ReLU, Dropout 0,35 и семь выходов. Softmax преобразует выходы в оценки принадлежности к категориям. Для итоговых вероятностей дополнительно настроена температура по val [5].")
p("Сравнение выполнено на одном фиксированном разбиении и одном seed. Оно показывает результат этих запусков, но не доказывает общее превосходство одной архитектуры во всех условиях.")

page("Данные и защита от утечки копий")
p("Использованы 22 909 изображений из подготовленной части А. Состав файлов и семь категорий сохранены. До первого обучения создан отдельный манифест эксперимента: близкие копии фотографий объединены для разбиения, чтобы уменьшить риск появления одной фотографии в train и test.")
p(f"Среди кандидатов dHash дополнительно проверены корреляция серых миниатюр 64 × 64 и локальный SSIM. Пороги заданы до обучения: NCC не ниже 0,985 и SSIM не ниже 0,90, окно 7 × 7. Все {protocol['photo_blocked_pairs']} подходящих пар находятся внутри одной выборки. Получено {protocol['photo_non_singleton_groups']} групп размера больше одного; максимальный размер — {protocol['largest_photo_group']} изображения. Группы обозначают сходство фотографий, а не распознанные личности.")
table(["Категория","Train","Val","Test"],[
    (label,protocol["class_split_counts"]["train"][i],protocol["class_split_counts"]["val"][i],protocol["class_split_counts"]["test"][i]) for i,label in enumerate(LABELS)
]+[("Всего",16036,3438,3435)],[5.3,3.9,3.9,3.9],9.5)
p("После размещения групп оставшиеся отдельные фотографии распределены по точным целочисленным квотам классов с seed 42. Числа совпадают с частью А; принадлежность отдельных файлов к выборкам изменилась. Старый манифест части А не перезаписывался и не использовался для предварительного обучения модели.")
p("Физические папки изображений остались от части А. Роль train, val или test задаётся колонкой split нового манифеста, а не именем папки в prepared_path. Загрузчик выбирает строки по новому разбиению.")
p("Проверены непересекающиеся пути, байтовые и пиксельные SHA256, а также группы сильного сходства. Более слабые совпадения dHash не превращались в ID людей. Повтор одного человека на разных снимках всё ещё возможен, а ошибки возрастных меток не исправлялись догадками по внешности.")
p("Контрольная сумма манифеста эксперимента SHA256", "Caption")
code(protocol["experiment_manifest_sha256"])
p("Полный протокол, частоты и оценки сходства находятся в data/protocol.json и data/photo_similarity_scores.csv. Официальное описание и условия UTKFace приведены в части А и первоисточнике [8].")

page("Настройки обучения и регуляризация")
table(["Параметр","Обучение классификатора","Дообучение CNN"],[
    ("Обучаемая часть","Линейный слой или MLP","Последний блок ResNet18 и MLP"),
    ("Оптимизатор","AdamW","AdamW"),
    ("Начальный learning rate","0,001","0,00002 для CNN; 0,0001 для MLP"),
    ("Batch size","256 векторов признаков","32 изображения"),
    ("Максимум эпох","40; patience 8","3; patience 2"),
    ("Weight decay","0,01","0,01"),
    ("Потеря","Cross entropy; обычная или с весами","Cross entropy с весами классов"),
    ("Аугментация","Нет изменения исходных изображений","Горизонтальный переворот 0,5; яркость и контраст ±15%; насыщенность ±10%"),
    ("Защита от переобучения","Dropout 0,35 в MLP; выбор лучшей эпохи по val","Заморожены ранние блоки и статистики BatchNorm; clip norm 5"),
    ("Выбор эпохи","Максимальный val macro F1; при близком равенстве — меньшая val cross entropy","Тот же критерий, включая исходную замороженную модель")
],[3.7,6.3,7],9)
p("Все изображения приводятся к RGB 224 × 224. Нормализация: RGB / 255, затем среднее [0,485; 0,456; 0,406] и стандартное отклонение [0,229; 0,224; 0,225]. Изображения val и test не аугментируются. Для новых фотографий выделяется лицо и применяется тот же порядок нормализации.")
p("Веса классов определены только по train: Ntrain / (7 × ntrain,c). Редкая категория 13–17 получает больший вес. При этом веса не гарантируют улучшение всех метрик; эффект проверен сравнением запусков, а состав val и test не выравнивался искусственно.")
p("В замороженном режиме признаки CNN один раз вычислены и сохранены. Каждая эпоха классификатора использует весь train, а не уменьшенную демонстрационную подвыборку. Это ускоряет CPU-обучение, сохраняя реальную оптимизацию классификатора. В дообучении изображения снова проходят через CNN с вычислением градиентов последнего блока.")
p("Вычисления выполнены на AMD Ryzen 5 5500U без CUDA, float32. Для CNN использовано шесть потоков CPU. Зависимости и версии зафиксированы в requirements.txt; начальные веса загружены из официального Torchvision [4].")
if meta.get("fine_tuning_attempted") and meta.get("patience")==8:
    p("Примечание к машинным метаданным: в сохранённом запуске дообучения поле patience унаследовало значение 8 от базового классификатора. Фактический код использовал patience 2, как указано выше; выполнены все три эпохи. Это уточнение не изменяет веса и результаты. Подробность сохранена в results/metadata_note.json.","Caption")

page("Сравнение реальных запусков")
order=sorted(experiments,key=lambda r:-r["validation"]["macro_f1"])
short=lambda r:r["experiment"].replace("mobilenet_v2","MobileNetV2").replace("resnet18","ResNet18").replace("_"," ")
table(["Вариант","Лучшая эпоха","Val accuracy","Val macro F1"],[
    (short(r),r["best_epoch"],pct(r["validation"]["accuracy"],2),d(r["validation"]["macro_f1"])) for r in order
],[8.4,2.6,3,3],8.5)
pic("model_comparison.png",caption="Рисунок 2 Сравнение вариантов по валидационному macro F1")
p(f"Выбран {meta['experiment']}. Его валидационная точность — {pct(meta['validation']['accuracy'],2)}, macro F1 — {d(meta['validation']['macro_f1'])}. Основной критерий — macro F1, который даёт каждой категории одинаковую важность и снижает влияние численного преимущества группы 18–30.")
p("В таблице приведены метрики лучших сохранённых эпох, а не последних эпох обучения. Эти значения относятся к val; итоговые тестовые показатели приводятся отдельно. Модель не выбиралась по результатам на test или на внешних фотографиях.")
plain=read(R/"experiments/resnet18_linear_unweighted/validation_class_report.json")["13–17"]
weighted=read(R/"experiments/resnet18_linear_weighted/validation_class_report.json")["13–17"]
p(f"В линейной ResNet18 веса классов повысили recall категории 13–17 с {pct(plain['recall'])} до {pct(weighted['recall'])}, но precision снизился с {pct(plain['precision'])} до {pct(weighted['precision'])}. Балансировка чаще находит редкую группу, одновременно создавая больше ложных ответов. Поэтому решение принималось по общей валидационной метрике, а не только по recall одного класса.")

page("Кривые обучения и переобучение")
pic("training_curves.png",caption="Рисунок 3 Потери точность и macro F1 лучших замороженных вариантов обеих архитектур")
p("Для замороженных вариантов train-метрики рассчитаны в режиме оценки на исходных обучающих признаках после каждой эпохи. Train loss и val loss на графике — обычная невзвешенная cross entropy; взвешенная оптимизируемая потеря отдельно сохранена как train_objective. Поэтому отображаемые потери можно сопоставлять между выборками.")
p("Рост train при остановке улучшения val показывает переобучение. Выбор лучшей эпохи, Dropout, weight decay и уменьшение learning rate ограничивают этот эффект, но не устраняют нехватку и шумность данных отдельных категорий.")
fine=[r for r in experiments if r.get("fine_tuning_attempted")]
if fine:
    page("Дообучение последнего блока")
    ft=fine[0];base=next(r for r in experiments if r["experiment"]==ft["fine_tuning_base"])
    p(f"Дообучение ResNet18: максимум {ft['epochs_max']} эпох, выполнено {ft['epochs_trained']}, лучшая эпоха {ft['best_epoch']}. Изменение val macro F1 относительно базы — {d(ft['validation']['macro_f1']-base['validation']['macro_f1'])}. Значение эпохи 0 означало бы, что исходная замороженная модель осталась лучше.")
if (F/"fine_tuning_curves.png").exists():
    pic("fine_tuning_curves.png",caption="Рисунок 4 Дообучение последнего блока ResNet18")
    p("В дообучении train-метрики собраны онлайн по аугментированным пакетам до обновлений, а val — без аугментации после эпохи. Их абсолютный разрыв нельзя интерпретировать так же, как у замороженных вариантов.","Caption")

page("Итоговое тестирование")
p("Тестовая выборка содержит 3 435 изображений и не использовалась для обучения, ранней остановки, выбора модели или настройки температуры. Перед тестом сохранены выбранный вариант, контрольная сумма весов и манифеста. Повторный запуск финального тестового скрипта отклоняется, если итог уже записан.")
table(["Метрика","Значение","Смысл"],[
    ("Accuracy",pct(test["accuracy"],2),"Доля правильных категорий"),
    ("Macro F1",d(test["macro_f1"]),"Средний F1 семи категорий с равным весом"),
    ("Balanced accuracy",pct(test["balanced_accuracy"],2),"Средний recall семи категорий"),
    ("Weighted F1",d(test["weighted_f1"]),"F1 с весами по размеру тестовых классов"),
    ("Cross entropy",d(test["cross_entropy"]),"Качество предсказанного распределения вероятностей"),
    ("Ошибка по индексу категории",d(test["mean_absolute_class_distance"]),"Среднее |predicted_class − true_class|; это не ошибка в годах"),
    ("В пределах соседнего класса",pct(test["within_one_class_accuracy"],2),"Совпадение или отклонение не больше одной категории")
],[4.3,2.7,10],9)
p(f"95-процентный bootstrap-интервал accuracy: {pct(test['accuracy_ci95'][0],2)}–{pct(test['accuracy_ci95'][1],2)}; macro F1: {d(test['macro_f1_ci95'][0])}–{d(test['macro_f1_ci95'][1])}. Использовано 500 повторных выборок групп сходных фотографий. Это условная неопределённость внутри данного набора, не интервал для новых людей или населения.")
p(f"Baseline, всегда выбирающий самый частый класс train 18–30: accuracy {pct(test['majority_baseline']['accuracy'],2)}, macro F1 {d(test['majority_baseline']['macro_f1'])}. Изменение accuracy итоговой модели относительно baseline — {d(100*(test['accuracy']-test['majority_baseline']['accuracy']),2)} процентного пункта.")
p("Precision — доля верных ответов среди предсказаний данной категории; recall — доля найденных примеров категории. F1 — их гармоническое среднее, 2 × precision × recall / (precision + recall). Macro F1 усредняет F1 по семи категориям без весов по их размеру [6].")
table(["Категория","Precision","Recall","F1","Фото"],[
    (label,d(classes[label]["precision"]),d(classes[label]["recall"]),d(classes[label]["f1-score"]),int(classes[label]["support"])) for label in LABELS
],[4.1,3.2,3.2,3.2,3.3],9)

page("Матрица ошибок и различия категорий")
pic("confusion_normalized.png",width=14.5,caption="Рисунок 5 Матрица ошибок в процентах по истинной категории")
p("Строка — категория по метке, столбец — предсказание. Диагональ показывает правильные ответы. Ниже те же результаты в количестве изображений; полные изображения обеих матриц включены в приложения.")
cm=test["confusion_matrix"]
table(["Метка / ответ"]+LABELS,[(LABELS[i],*cm[i]) for i in range(7)],[3]+[2]*7,8,padding=40)
rank=sorted(LABELS,key=lambda label:classes[label]["f1-score"],reverse=True)
p(f"Наибольший F1 у категории {rank[0]} — {d(classes[rank[0]]['f1-score'])}; наименьший у {rank[-1]} — {d(classes[rank[-1]]['f1-score'])}. Сравнение следует учитывать вместе с количеством тестовых примеров, особенно для малочисленных групп.")

page("Анализ ошибок и примеры")
p(f"Среди неправильных ответов {pct(test['neighboring_fraction_among_errors'],1)} приходится на соседние категории. Интервалы имеют разную ширину; ошибка на один индекс категории не означает одинаковое число лет.")
pairs=sorted([(cm[i][j],i,j) for i in range(7) for j in range(7) if i!=j],reverse=True)[:5]
table(["Метка","Предсказано","Ошибок"],[(LABELS[i],LABELS[j],count) for count,i,j in pairs],[5.7,5.7,5.6],9)
p("Внешние признаки возраста меняются постепенно, тогда как границы классов жёсткие. Снимки около 12/13, 17/18, 30/31 и других границ могут быть похожи, но иметь разные метки. Освещение, поворот, перекрытия и недостаток деталей также затрудняют классификацию. Отдельные ошибки могут объясняться неверной возрастной разметкой; без независимой проверки это остаётся гипотезой, а не установленной причиной.")
pic("correct_report.png",caption="Рисунок 6 Примеры правильных ответов с высокой оценкой модели")
pic("incorrect_report.png",caption="Рисунок 7 Примеры неправильных ответов с высокой оценкой модели")
p("Примеры выбраны детерминированно по наибольшей оценке внутри категории. Это иллюстрации уверенных успехов и ошибок, а не случайная выборка для оценки качества. Файлы и вероятности сохранены отдельно. Высокая оценка не гарантирует правильный ответ.","Caption")

page("Влияние качества изображения")
p("Выполнены два разных анализа. Первый — сравнение ошибок на квартилях резкости и яркости с порогами, вычисленными по train. Он показывает ассоциации, которые могут зависеть и от состава возрастных классов. Второй — контролируемое ухудшение одних и тех же тестовых фотографий.")
subgroups=read(R/"quality_subgroups.json")
low=next(r for r in subgroups if r["measure"]=="laplacian_variance" and r["quartile"]==1)
high=next(r for r in subgroups if r["measure"]=="laplacian_variance" and r["quartile"]==4)
p(f"В нижнем квартиле дисперсии лапласиана test: {low['n']} снимков, accuracy {pct(low['accuracy'],2)}; в верхнем: {high['n']} снимков, accuracy {pct(high['accuracy'],2)}. Это наблюдение не отделяет влияние резкости от возраста, содержания и разметки фотографий.")
pic("controlled_quality.png",caption="Рисунок 8 Контролируемое ухудшение одинаковых отложенных изображений")
table(["Условие","Фото","Accuracy","Macro F1"],[
    (label,r["n"],pct(r["accuracy"],2),d(r["macro_f1"])) for label,r in zip(("Исходные","Gaussian blur radius 2","JPEG quality 20","Уменьшение до 32 × 32"),quality["results"])
],[7.2,2.2,3.8,3.8],9)
p("Для контролируемого анализа выбрано по 50 изображений каждой категории, всего 350, seed 123. Этот диагностический поднабор сбалансирован и отличается по распределению от полного test. Его исходные и ухудшенные результаты сравниваются попарно; по нему не выбирались веса или параметры модели.")
baseline_q=quality["results"][0]
changes=[f"{r['condition']}: Δmacro F1 {d(r['macro_f1']-baseline_q['macro_f1'])}" for r in quality["results"][1:]]
p("Измеренные изменения относительно исходных снимков: "+"; ".join(changes)+".")
p("Результат одного преобразования не доказывает монотонную зависимость от любого качества фотографии. В реальных снимках одновременно меняются разрешение, освещение, резкость и положение лица. Подробные результаты квартилей и перечень 350 файлов сохранены в quality_subgroups.json и controlled_quality.json.")

page("Вероятности и калибровка")
p(f"Для выбранной модели по val настроен один положительный параметр температуры T = {d(calibration['temperature'])}. Вероятности рассчитываются как softmax(logits / T). Параметр минимизирует невзвешенную валидационную cross entropy; категории argmax при этом не меняются [5].")
table(["Показатель","До настройки","После настройки"],[
    ("Val cross entropy",d(calibration["val_cross_entropy_before"]),d(calibration["val_cross_entropy_after"])),
    ("Test cross entropy",d(test["uncalibrated_metrics"]["cross_entropy"]),d(test["cross_entropy"])),
    ("Test Brier multiclass",d(test["uncalibrated_metrics"]["brier_multiclass"]),d(test["brier_multiclass"])),
    ("Test ECE по 15 интервалам",d(test["uncalibrated_metrics"]["ece_15_bins"]),d(test["ece_15_bins"]))
],[6.8,5.1,5.1],9.5)
if (F/"calibration.png").exists():pic("calibration.png",width=15,caption="Рисунок 9 Сопоставление уверенности и доли верных ответов на test")
p("Температура выбрана только по val. Сравнение на test выполнено после фиксации модели и не использовалось для повторной настройки. Калибровка не превращает внешность в доказательство возраста и не гарантирует качество на других камерах, условиях съёмки или новых людях.")
p("В демонстрации отображаются все семь оценок, а не только победившая категория. Уверенный неправильный ответ возможен; примеры таких случаев приведены выше. Система не проверяет возраст по документам и не устанавливает личность человека.")

page("Новые фотографии вне набора")
p("Внешняя проверка выполнена после выбора модели на трёх снимках NASA 2023–2024 годов. Их SHA256 отсутствуют среди исходных файлов UTKFace; даты и авторство сохранены по страницам источников. Это примеры работы на новых фотографиях, а не оценка обобщения на всех людях.")
pic("external_examples.png",caption="Рисунок 10 Ответы итоговой модели на новых фотографиях",folder=R)
table(["Фото","Дата","Эталонная категория","Ответ модели"],[
    (r["name"],r["photo_date"],r["expected_category"],r["category"]) for r in external
],[5.2,3.2,4.3,4.3],9)
p(f"По данным источников категория совпала в {sum(r['correct'] for r in external)} из {len(external)} случаев. Выборка слишком мала и охватывает только две категории, поэтому её долю верных ответов нельзя выдавать за внешнюю точность системы.")
errors=[r for r in external if not r["correct"]]
if errors:
    worst=max(errors,key=lambda r:r["confidence"])
    p(f"Наиболее уверенный неверный внешний ответ: {worst['name']}, модель выбрала {worst['category']} вместо {worst['expected_category']}, оценка {pct(worst['confidence'])}. Кадрирование детектором и условия новых снимков отличаются от подготовленных лиц UTKFace; их вклад в ошибки отдельно не установлен. Эти примеры показывают, что хорошая работа интерфейса и результат внутреннего test не гарантируют надёжный ответ на произвольном новом портрете.")
p("Возраст относится к дате съёмки: Christina Koch — 44 года на 29.03.2023, Don Pettit — 69 лет на 10.09.2024. Для Nichole Ayers NASA сообщала возраст 32 года в декабре 2021; и дата 2024 в EXIF, и противоречивый 2022 год в текстовом описании оставляют её в интервале 31–44. Текущий возраст людей при разметке фотографий не использовался [10–15].")
p("Кредиты фотографий: NASA / Josh Valcarcel; NASA / Bill Ingalls. Две фотографии обрезаны авторами страниц Commons из более широких кадров. Правила использования и ссылки сохранены в external/sources.json. Отсутствие совпадающих файлов не доказывает отсутствие этих людей в других изображениях UTKFace [9].")

page("Демонстрация на компьютере")
p("Приложение выполняет обработку локально. Фотографии не отправляются на сервер. На подготовленном компьютере демонстрация запускается файлом Start_Demo.cmd; для переноса на другой компьютер зависимости устанавливаются по README.txt.")
table(["Шаг","Действие и результат"],[
    ("1","Нажать «Выбрать фотографию» и открыть JPG или PNG."),
    ("2","Детектор YuNet выделяет лица; при нескольких лицах выбрать нужное в списке."),
    ("3","Для готового тесно обрезанного кадра лица можно включить соответствующий режим."),
    ("4","Приложение учитывает EXIF, выравнивает наклон по глазам, вырезает квадрат лица и приводит его к RGB 224 × 224."),
    ("5","Модель выводит возрастную категорию и семь оценок. Если лицо не найдено, приложение предлагает другой снимок.")
],[1.5,15.5],10)
p("Программа использует официальный детектор OpenCV YuNet. Он не распознаёт личность. Поля на фотографии и рамка показывают выбранное лицо; возраст рассчитывается отдельной обученной моделью. В тесте UTKFace повторная детекция не применялась, потому что лица уже подготовлены [7].")
if (F/"demo_prediction.png").exists():pic("demo_prediction.png",caption="Рисунок 11 Пример вывода локального инференса для новой фотографии")
p("Проверены чтение модели из пути с кириллицей, согласованность прямого инференса и кэшированных признаков, форма и сумма вероятностей, сохранение и загрузка весов, одинаковая аугментация при одинаковом seed, отказ на пустом изображении и обнаружение двух лиц.")
if (R/"demo_verification.json").exists() and read(R/"demo_verification.json")["checkpoint_sha256"]==selection["checkpoint_sha256"]:
    p("Интерфейс проверен в работающем окне на валидационном изображении, затем с итоговыми весами через Start_Demo.ps1: открыта новая фотография Ayers, выделено лицо и показаны все семь оценок. Работоспособность интерфейса не означает правильность ответа модели.")
latency=test["classifier_latency_cpu_threads_4"]
p(f"Медиана времени классификации одного готового лица на CPU с четырьмя потоками — {d(latency['median_ms'],1)} мс, 95-й процентиль — {d(latency['p95_ms'],1)} мс, 20 повторов после прогрева. Сюда не входят открытие файла, выделение лица и отрисовка окна. Размер итогового чекпойнта — {d(test['checkpoint_bytes']/1024**2,1)} МиБ.")

page("Воспроизводимость и передача модели")
p("Итоговые веса сохранены в models/best_age_model.pt. Чекпойнт содержит состояние CNN, классификатор, нормализацию признаков, температуру и параметры входа. Программа загружает его с weights_only=True; загрузка не требует повторного скачивания ImageNet-весов.")
p("SHA256 итогового чекпойнта","Caption");code(selection["checkpoint_sha256"])
table(["Материал","Файл или папка"],[
    ("Выбор модели до теста","results/selected_model.json"),
    ("Гиперпараметры и разделение","data/protocol.json; data/manifest.csv"),
    ("Реальные журналы эпох","results/experiments/*/history.csv"),
    ("Сравнение моделей","results/model_comparison.csv"),
    ("Метрики и предсказания test","test_metrics.json; test_predictions.csv; test_predictions.npz"),
    ("Классы и ошибки","classification_report.json; confusion_counts.csv; figures"),
    ("Качество и внешние примеры","controlled_quality.json; quality_subgroups.json; external_predictions.json"),
    ("Проверки","results/verification.json; scripts/verify_bc.py"),
    ("Запуск приложения","Start_Demo.cmd; Start_Demo.ps1; demo/app.py"),
    ("Полный исходный код","scripts; demo; requirements.txt; README.txt")
],[6,11],9)
p("В архиве передачи сохранён итоговый чекпойнт; остальные экспериментальные веса остаются в локальной папке models. Кэши признаков, исходные и все подготовленные фотографии в компактный архив не включаются. Для повторного обучения нужна папка данных части А рядом с папкой bc.")
code("python -m venv .venv\n.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt\n# Запуск готового приложения из папки bc\n.\\.venv\\Scripts\\python.exe demo/app.py\n# Обучение и проверка: последовательность и защита от перезаписи\n# описаны в README.txt; тест запускается после select_model.py")
p("Запуски воспроизводимы по коду, версиям, seed, манифесту и контрольным суммам. Битовая идентичность весов между разными версиями библиотек или аппаратными платформами не обещается. Сохранённые результаты позволяют проверить фактически выполненный запуск.")

page("Проверка выполнения части Б")
table(["Пункт ТЗ","Выполненный результат"],[
    ("Б1 Изучить подходы","Сопоставлены CNN с нуля, перенос обучения, оценка возраста DEX и классификация интервалов; приведены первоисточники."),
    ("Б2 Выбрать архитектуру","Реально сравнены ResNet18 и MobileNetV2; итог выбран по val macro F1."),
    ("Б3 Определить структуру","RGB 224 × 224 → CNN → стандартизация признаков → классификатор → семь вероятностей."),
    ("Б4 Реализовать на Python","Реализация PyTorch, сохранён полный исходный код."),
    ("Б5 Настроить обучение","Зафиксированы эпохи, batch size, learning rate, cross entropy, AdamW, scheduler и регуляризация."),
    ("Б6 Провести обучение","Использован весь train, 16 036 изображений; обучены шесть базовых вариантов и выполнено дообучение CNN."),
    ("Б7 Следить за val","После каждой эпохи записаны val loss, accuracy и macro F1; лучшая эпоха сохранена."),
    ("Б8 Улучшить модель","Проверены веса классов, MLP, Dropout, weight decay, перенос весов, аугментация и дообучение последнего блока."),
    ("Б9 Сравнить подходы","Таблица и графики двух архитектур и вариантов классификатора, без подбора по test."),
    ("Б10 Сохранить веса","models/best_age_model.pt и контрольная сумма SHA256."),
    ("Б11 Графики обучения","Реальные кривые loss, accuracy, macro F1 и сравнение моделей."),
    ("Б12 Передать на тест","Выбор зафиксирован в selected_model.json перед итоговым test."),
    ("Б13 Материалы для презентации","Описание, схема модели, параметры, таблицы, графики и выводы включены в отчёт и архив.")
],[4.7,12.3],9)
p("Время, эпохи и метрики относятся к выполненным запускам. Обучение с нуля собственной CNN не заявляется как проведённое; оно было одним из рассмотренных, но не выбранных подходов.")

page("Проверка выполнения части С и оговорки")
table(["Пункт ТЗ","Выполненный результат"],[
    ("С1 Отложенный test","3 435 изображений; без участия в обучении, выборе эпох, модели и температуры."),
    ("С2 Основные метрики","Accuracy, macro и weighted F1, balanced accuracy, precision/recall/F1 по классам, cross entropy и интервалы."),
    ("С3 Матрица ошибок","Сохранены количества, нормализация по строкам и PNG-графики."),
    ("С4 Анализ ошибок","Показаны сильные и слабые классы, частые пары путаницы, ограничения меток и влияние качества."),
    ("С5 Новые фотографии","Три независимых файла NASA с датами, ссылками, эталонными категориями и реальными предсказаниями."),
    ("С6 Примеры ответов","Правильные и неправильные ответы, файлы и вероятности; указан способ отбора примеров."),
    ("С7 Демонстрация","Локальный выбор фотографии, выделение лица, обработка, модель, категория и семь оценок.")
],[4.7,12.3],9.5)
p("Оценка на данном test не равна оценке на новых людях: надёжных ID нет. Группы сходства защищают от части копий, но могут пропустить изменённые фотографии и объединить похожие разные лица. Оставшиеся слабые кандидаты dHash не разобраны полностью.")
p("Метки возраста оценены алгоритмом и человеком, поэтому могут содержать ошибки. Категории неравны по ширине и количеству примеров; подростковая группа малочисленна. Данные не представляют население, а различия метрик по полу или этническим группам отдельно не исследовались. Демографическая справедливость не заявляется.")
p("Условия UTKFace ограничивают использование данных некоммерческими исследованиями. Учебная демонстрация не подтверждает возраст и не гарантирует качество на иных типах снимков. Три внешних примера не заменяют большой независимый набор с надёжной разметкой и идентификаторами.")
p("Следующее содержательное улучшение — собрать независимый набор новых фотографий с проверенными категориями и ID, затем сравнить модели на раздельных людях. Дальнейший подбор параметров должен выполняться на новом обучающем/валидационном протоколе, с отдельным финальным тестом. Текущий test не следует превращать в набор для настройки.")

page("Источники")
sources=[
    ("[1] He K., Zhang X., Ren S., Sun J. Deep Residual Learning for Image Recognition. CVPR 2016.","https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html"),
    ("[2] Sandler M. et al. MobileNetV2 Inverted Residuals and Linear Bottlenecks. CVPR 2018.","https://openaccess.thecvf.com/content_cvpr_2018/papers/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.pdf"),
    ("[3] Rothe R., Timofte R., Van Gool L. DEX Deep EXpectation of Apparent Age from a Single Image. ICCV Workshops 2015.","https://openaccess.thecvf.com/content_iccv_2015_workshops/w11/papers/Rothe_DEX_Deep_EXpectation_ICCV_2015_paper.pdf"),
    ("[4] PyTorch Transfer Learning Tutorial и официальные модели Torchvision.","https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html"),
    ("[5] Guo C. et al. On Calibration of Modern Neural Networks. ICML 2017.","https://proceedings.mlr.press/v70/guo17a.html"),
    ("[6] scikit-learn classification report и balanced accuracy.","https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html"),
    ("[7] OpenCV FaceDetectorYN и модель YuNet. Лицензия модели включена в архив.","https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet"),
    ("[8] UTKFace Официальное описание схема разметки и License Claim.","https://susanqq.github.io/UTKFace/"),
    ("[9] NASA Images and Media Usage Guidelines.","https://www.nasa.gov/nasa-brand-center/images-and-media/"),
    ("[10] Портрет Nichole Ayers Дата и авторство.","https://commons.wikimedia.org/wiki/File:NASA_Astronaut_Nichole_Ayers_(jsc2024e013656).jpg"),
    ("[11] Портрет Christina Koch Дата и авторство.","https://commons.wikimedia.org/wiki/File:Christina_Koch_Artemis_2_Crew_Portrait.jpg"),
    ("[12] Портрет Don Pettit Дата и авторство.","https://commons.wikimedia.org/wiki/File:Don_Pettit_2024_(portrait_crop).jpg"),
    ("[13] NASA Состав кандидатов 2021 Возраст Nichole Ayers.","https://www.nasa.gov/news-release/nasa-selects-new-astronaut-recruits-to-train-for-future-missions/"),
    ("[14] Fundación Princesa de Asturias Биография Christina Koch.","https://www.fpa.es/en/princess-of-asturias-awards/laureates/2026-christina-koch/?texto=trayectoria"),
    ("[15] NASA Don Pettit Семидесятилетие 20 апреля 2025.","https://www.nasa.gov/news-release/nasa-astronaut-don-pettit-to-discuss-seven-month-space-mission/")]
for title,url in sources:
    paragraph=p(title+"\n"+url);paragraph.paragraph_format.space_after=Pt(5);paragraph.paragraph_format.line_spacing=1
    for run in paragraph.runs:run.font.size=Pt(8.5)
p("Проверено 2 декабря 2026 года. Все результаты моделей и графики получены выполнением приложенного кода. Полные ссылки и контрольные суммы внешних файлов находятся в external/sources.json и sources.","Caption")

for i,(file,title) in enumerate((("model_core.py","Определение модели и подготовка входа"),
                                ("train_heads.py","Обучение классификаторов"),
                                ("fine_tune.py","Дообучение последнего блока"),
                                ("evaluate_model.py","Итоговые метрики и проверка качества"),
                                ("inference.py","Обработка новой фотографии")),1):
    (page if i==1 else h)(f"Приложение {i} {title}")
    p(f"Полный исходный код scripts/{file}. Прочие скрипты, интерфейс и инструкция запуска находятся в архиве.")
    code((BC/"scripts"/file).read_text(encoding="utf-8"))
for root in (DOC._element,DOC.styles._element):
    for border in list(root.xpath(".//w:pBdr")):border.getparent().remove(border)
DOC.core_properties.title="Обучение и проверка модели определения возрастной категории"
DOC.core_properties.subject="Части Б и С проекта по машинному обучению";DOC.core_properties.author="Кирилл"
DOC.core_properties.created=datetime.now(timezone.utc);DOC.core_properties.modified=datetime.now(timezone.utc)
output=BC/"Части_Б_С_Обучение_и_тестирование.docx";DOC.save(output);print(output,flush=True)
