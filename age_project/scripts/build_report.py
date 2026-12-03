"""Build the Russian project report from measured results and actual source code."""
import csv
import json
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

BASE=Path(__file__).resolve().parents[1]
R=BASE/"results_final"
S=json.loads((R/"summary.json").read_text(encoding="utf-8"))
PROV=json.loads((BASE/"data"/"provenance.json").read_text(encoding="utf-8"))
DOC=Document()
sec=DOC.sections[0]
sec.page_width=Cm(21); sec.page_height=Cm(29.7)
sec.top_margin=Cm(1.7); sec.bottom_margin=Cm(1.7)
sec.left_margin=Cm(2); sec.right_margin=Cm(2)
sec.footer_distance=Cm(.7)
for name in ("Normal","Title","Subtitle","Heading 1","Heading 2","Heading 3","Caption"):
    st=DOC.styles[name]; st.font.name="Arial"; st.font.color.rgb=RGBColor(0,0,0)
    st._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"),"Arial")
DOC.styles["Normal"].font.size=Pt(10.5)
DOC.styles["Normal"].paragraph_format.space_after=Pt(6)
DOC.styles["Normal"].paragraph_format.line_spacing=1.12
DOC.styles["Title"].font.size=Pt(23)
DOC.styles["Heading 1"].font.size=Pt(15)
DOC.styles["Heading 2"].font.size=Pt(12)
DOC.styles["Caption"].font.size=Pt(9)
DOC.styles["Caption"].font.italic=False
footer=sec.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
rr=footer.add_run(); field=OxmlElement("w:fldSimple"); field.set(qn("w:instr"),"PAGE"); rr._r.addnext(field)


def p(text,style=None): return DOC.add_paragraph(text,style)
def h(text): return DOC.add_heading(text,1)
def page(title): DOC.add_page_break(); h(title)
def n(v): return f"{v:,}".replace(","," ")
def pic(name,width=17,caption=None):
    paragraph=DOC.add_paragraph(); paragraph.paragraph_format.space_after=Pt(3)
    paragraph.add_run().add_picture(str(R/name),width=Cm(width))
    if caption: p(caption,"Caption")


def table(headers,rows,widths=None,size=9.5,padding=65):
    t=DOC.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    if widths:
        for col,w in zip(t.columns,widths): col.width=Cm(w)
    for cell,text in zip(t.rows[0].cells,headers): cell.text=str(text)
    for values in rows:
        for cell,text in zip(t.add_row().cells,values): cell.text=str(text)
    for i,row in enumerate(t.rows):
        pr=row._tr.get_or_add_trPr()
        cant=OxmlElement("w:cantSplit"); pr.append(cant)
        if i==0: repeat=OxmlElement("w:tblHeader"); pr.append(repeat)
        for j,c in enumerate(row.cells):
            if widths: c.width=Cm(widths[j])
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr=c._tc.get_or_add_tcPr()
            borders=OxmlElement("w:tcBorders")
            for edge in ("top","left","bottom","right"):
                e=OxmlElement("w:"+edge); e.set(qn("w:val"),"single"); e.set(qn("w:sz"),"4"); e.set(qn("w:color"),"D9D9D9"); borders.append(e)
            tcpr.append(borders)
            shade=OxmlElement("w:shd"); shade.set(qn("w:fill"),"DCE7ED" if i==0 else "F4F7F9" if i%2==0 else "FFFFFF"); tcpr.append(shade)
            margins=OxmlElement("w:tcMar")
            for edge in ("top","bottom","left","right"):
                e=OxmlElement("w:"+edge); e.set(qn("w:w"),str(padding) if edge in ("top","bottom") else "85"); e.set(qn("w:type"),"dxa"); margins.append(e)
            tcpr.append(margins)
            for pp in c.paragraphs:
                pp.paragraph_format.space_after=Pt(0); pp.paragraph_format.line_spacing=1.0
                if len(headers)>3: pp.alignment=WD_ALIGN_PARAGRAPH.CENTER
                for run in pp.runs: run.font.size=Pt(size); run.bold=i==0
    return t


def code(text):
    for line in text.rstrip().splitlines():
        pp=p(""); pp.paragraph_format.space_after=Pt(0); pp.paragraph_format.line_spacing=1
        pp.paragraph_format.keep_together=True
        wrap=OxmlElement("w:wordWrap"); wrap.set(qn("w:val"),"1"); pp._p.get_or_add_pPr().append(wrap)
        run=pp.add_run(line.expandtabs(4) if line else " ")
        run.font.name="Consolas"; run.font.size=Pt(8)


p("Подготовка данных для определения возрастной категории","Title")
p("Часть А проекта по машинному обучению","Subtitle")
p("Кирилл  •  2 декабря 2026 года")
h("Результат работы")
p(f"Для проекта выбран UTKFace Aligned and Cropped Faces. Получена публичная копия архива, реально проверены {n(S['image_files'])} изображений, подготовлены метки семи категорий, RGB-изображения 224 × 224 и стратифицированные выборки. В этом документе приведены измеренные результаты и исполняемый код подготовки и загрузки данных.")
p(f"После проверок сохранено {n(S['retained_images'])} изображений. Возраст по меткам в подготовленной выборке — от {S['age_min_retained']} до {S['age_max_retained']} лет. Обучающая выборка содержит {n(S['split_counts']['train'])} изображений, валидационная — {n(S['split_counts']['val'])}, тестовая — {n(S['split_counts']['test'])}.")
p("Надёжные идентификаторы людей отсутствуют. Точные дубликаты контролируются по содержимому, но независимость выборок по личности не гарантируется. Похожие изображения вынесены в отдельный список кандидатов для проверки.")
h("Паспорт набора данных")
table(["Характеристика","Значение"],[
    ("Датасет","UTKFace Aligned and Cropped Faces"),
    ("Авторы и публикация","Zhifei Zhang, Yang Song, Hairong Qi; CVPR 2017 [2]"),
    ("Заявлено авторами","Более 20 000 лиц; возраст от 0 до 116 лет [1]"),
    ("Измерено в полученном архиве",f"{n(S['image_files'])} изображений; размеры {', '.join(S['dimensions'])}"),
    ("Формат файлов",f"{', '.join(S['formats'])}; {', '.join(S['modes'])}; архив tar.gz"),
    ("Метка для проекта","Возраст из имени файла → class_id от 0 до 6"),
    ("Применение","Некоммерческий исследовательский учебный проект [1]")
],[5,12])
p("Обучение модели, оценка точности и демонстрация относятся к частям Б и С. В части А метрики предсказаний не рассчитываются.")

page("Источник и условия использования")
p("Официальный источник — страница UTKFace [1]. Авторы предоставляют исходные фотографии, выровненные лица и 68 ориентиров лица; обрезка выполнена Dlib. Возраст, пол и этническая категория оценены DEX и проверены человеком. Это разметка с возможными ошибками, а не документально подтверждённый возраст.")
p("В разделе License Claim разрешено только некоммерческое исследовательское использование. Изображения собраны из интернета; авторские права сохраняются у первоначальных владельцев. Стандартная лицензия вроде MIT или CC0 для фотографий на официальной странице не заявлена [1].")
p("2 декабря 2026 года официальная ссылка Aligned and Cropped Faces вернула HTTP 404. Использована сторонняя копия py97/UTKFace-Cropped на Hugging Face [3]. Её карточка указывает MIT, что расходится с условиями первоисточника. Для проекта применяются более ограничительные условия UTKFace. Полученная копия не объявляется официальной или побайтно тождественной исходному архиву: официальная контрольная сумма не найдена.")
table(["Параметр происхождения","Зафиксированное значение"],[
    ("Версия сторонней копии",PROV["mirror_revision"]),
    ("Размер архива",f"{n(PROV['archive_bytes'])} байт"),
    ("Имя архива","UTKFace.tar.gz"),
    ("Дата проверки источников","02.12.2026"),
    ("Контрольная сумма SHA256",PROV["sha256"][:32]+"\n"+PROV["sha256"][32:])
],[5.3,11.7],9)
DOC.add_heading("Формат возрастных меток",2)
p("Схема автора: [age]_[gender]_[race]_[date&time].jpg. В полученном архиве используется также окончание .jpg.chip.jpg. Скрипт проверяет все поля схемы, целочисленный возраст 0–116 и 17 цифр времени сбора. Пол и этническая категория не используются как признаки модели.")
p("Поле date&time — время добавления изображения в UTKFace, а не ID человека и не дата рождения. Из него нельзя надёжно восстановить личность или вычислить возраст.")
p("Для учебного исследования набор пригоден. Перед коммерческим использованием или публичным распространением фотографий нужны отдельно подтверждённые права. В архив приложений исходные и обработанные фотографии не включены; они сохранены в локальной папке данных. Примеры в отчёте предназначены для учебного обсуждения; перед публичным размещением следует проверить право показа.")

page("Возрастные категории и дисбаланс")
p("Сохраняются семь предложенных категорий. Все границы включительны; класс 65+ охватывает допустимые метки от 65 до 116. Возраст 0 поддерживается схемой даже при отсутствии таких фотографий в полученной копии.")
table(["ID","Категория","До очистки¹","После очистки","Доля %"],[
    (c["class_id"],c["category"],n(c["before_cleaning"]),n(c["retained"]),f"{100*c['retained']/S['retained_images']:.2f}") for c in S["category_counts"]
],[1.1,3.2,4.2,4.2,4.3])
p("¹ Только файлы с корректной меткой по строгой схеме; файлы с некорректными именами в категории не включены.","Caption")
pic("category_distribution.png",caption="Рисунок 1 Количество изображений в семи категориях после очистки")
p(f"Отношение размера наибольшего класса к наименьшему составляет {S['imbalance_max_min']:.2f}. Это дисбаланс, который нужно учитывать при обучении и оценке. Интервалы оставлены без изменения, чтобы сохранить поставленную задачу; малочисленные группы должны оцениваться отдельно.")
p("Для части Б рассчитаны веса классов только по train: Ntrain / (7 × ntrain,c). Они записаны в summary.json. Возможные решения — взвешенная функция потерь или выборка с весами внутри train; выбирать подход следует по val. Валидацию и тест искусственно выравнивать не следует.")

page("Распределение по каждому возрасту")
pic("age_distribution.png",caption="Рисунок 2 Распределение по возрастным меткам до и после очистки")
p("Ниже приведено число оставленных изображений для всех допустимых возрастов. Полные исходные и очищенные частоты сохранены в age_counts.csv. Ноль означает отсутствие такой метки, а не пропущенное измерение.")
with (R/"age_counts.csv").open(encoding="utf-8-sig",newline="") as f: ages={int(r["age"]):int(r["retained"]) for r in csv.DictReader(f)}
age_rows=[]
for i in range(30):
    cells=[]
    for offset in (0,30,60,90):
        age=i+offset; cells.extend([str(age) if age<=116 else "",n(ages[age]) if age<=116 else ""])
    age_rows.append(cells)
table(["Возраст","Фото"]*4,age_rows,[2.1,2.15]*4,8,padding=30)

page("Проверка файлов и качества")
p("Каждый файл проверен Pillow verify, затем повторно открыт и полностью декодирован через load. Проверены формат, размеры, цветовой режим, корректность имени и возраста. Повреждённые файлы и предупреждения декодера исключаются с записью причины; автоматическое восстановление обрезанных JPEG отключено.")
table(["Проверка","Фактический результат"],[
    ("Всего изображений",n(S["image_files"])),
    ("Ошибки декодирования",n(S["decode_errors"])),
    ("Предупреждения декодера",n(S["decoder_warnings"])),
    ("Некорректные имена или метки",n(S["invalid_labels"])),
    ("Исключено по любым ошибкам",n(S["excluded_issue_files"])),
    ("Размеры читаемых изображений","; ".join(f"{k}: {n(v)}" for k,v in S["dimensions"].items())),
    ("Форматы и режимы",str(S["formats"])+"; "+str(S["modes"]))
],[8.7,8.3])
pic("quality_distribution.png",caption="Рисунок 3 Измерения резкости и яркости читаемых файлов")
q=S["quality_flags_review_only"]
p(f"Для ручной проверки отмечено {n(q['laplacian_variance_lt_50'])} файлов с дисперсией лапласиана ниже 50, {n(q['mean_gray_lt_40'])} со средней яркостью ниже 40 и {n(q['mean_gray_gt_215'])} выше 215. Это рабочие пороги без калибровки под датасет; признаки могут пересекаться. Они не доказывают непригодность фотографии и не служат автоматическим фильтром.")
p(f"Медиана дисперсии лапласиана — {S['quality_quantiles']['laplacian_variance']['median']:.1f}, медиана яркости — {S['quality_quantiles']['gray_mean']['median']:.1f}. Метрика резкости зависит от размера и текстуры изображения; здесь она измеряется на исходном разрешении.")
p("Разрешение файла не отражает качество исходной съёмки. Низкая детализация, сжатие, освещение, поворот и перекрытие лица могут влиять на будущую модель. Автоматический анализ не проверяет достоверность возраста, наличие ровно одного лица или согласие человека на использование снимка.")

page("Дубликаты и ограничения независимости")
p("Выполнены две проверки точного совпадения: SHA256 байтов файла и SHA256 декодированных RGB-пикселей с размерами после учёта EXIF. При одинаковых пикселях и возрасте остаётся лексикографически первый путь. Если возраста различаются, вся группа исключается до ручного исправления разметки.")
table(["Показатель","Количество"],[
    ("Лишние байтовые копии среди читаемых файлов",n(S["byte_duplicate_excess_readable"])),
    ("Группы совпадающих пикселей с корректной схемой",n(S["pixel_duplicate_groups_valid"])),
    ("Лишние пиксельные копии в этих группах",n(S["pixel_duplicate_excess_valid"])),
    ("Удалено точных копий с одинаковым возрастом",n(S["duplicates_removed"])),
    ("Исключено файлов с конфликтующим возрастом",n(S["conflicting_age_files_excluded"])),
    ("Визуально подтверждено пар почти одинаковых фото",n(S["review_confirmed_photo_pairs"])),
    ("Дополнительно исключено после просмотра",n(S["review_excluded_files"])),
    ("Пары кандидатов по dHash",n(S["near_candidate_pairs"])),
    ("Из них между разными выборками",n(S["near_candidate_pairs_cross_split"]))
],[13.2,3.8])
p(f"Первичный поиск dHash при расстоянии Хэмминга не больше {S['near_dhash_radius']} дал {n(S['near_candidate_pairs_before_review'])} пар. Для RGB-миниатюр 64 × 64 дополнительно отобраны пары со средней абсолютной разностью не больше 3 и 99-м процентилем не больше 15 по шкале 0–255. Все {S['review_confirmed_photo_pairs']} таких пар просмотрены визуально и признаны копиями одной фотографии. Решения зафиксированы в photo_copy_review.csv; они не устанавливают личность человека.")
p(f"После просмотра удалено {S['review_same_age_copies_removed']} лишних копий с одинаковым возрастом и исключено {S['review_conflict_files']} файлов в группах с разными возрастами. Затем разбиение рассчитано заново. Оставшиеся пары dHash записаны в near_duplicate_candidates.csv; это кандидаты, а не подтверждённые копии или число людей.")
if (R/"near_examples.png").exists(): pic("near_examples.png",caption="Рисунок 4 Первые три пары кандидатов по расстоянию dHash")
p("dHash может совпадать у разных лиц и пропускать копии с сильной обрезкой или поворотом. Оставшиеся кандидаты автоматически не удалялись и не превращались в ID людей. Полный ручной разбор оставшегося списка не выполнен; новые подтверждённые решения потребуют повторного разбиения до обучения.")
p("Один человек на разных фотографиях может остаться в train и test. Без надёжных ID нельзя заявлять оценку на новых личностях. Тест в текущем виде оценивает обобщение на отложенные изображения полученной копии датасета.")

page("Подготовка изображений и меток")
table(["Этап","Принятое решение"],[
    ("Лицо","Используется готовая выровненная обрезка UTKFace. Повторный детектор не запускается."),
    ("Цвет","Учёт EXIF и перевод в RGB, три канала."),
    ("Единый размер","224 × 224, билинейное масштабирование. Исходные кадры квадратные; пропорции сохранены."),
    ("Хранение","PNG uint8 по папкам images / split / class_id; исходники сохраняются отдельно."),
    ("Преобразование в память","float32, деление RGB на 255, затем нормализация; форма C × H × W."),
    ("Метки","class_id int64 от 0 до 6, возраст и текст категории сохранены в CSV."),
    ("Разделение","Стратификация по class_id, фиксированный seed 42, без использования личности.")
],[4.3,12.7])
p("Размер 224 × 224 выбран как рабочий контракт для последующей реализации ResNet18 или MobileNetV2. Это решение подготовки, а не результат отдельного согласования с внешним разработчиком. Если в части Б потребуется другой вход, скрипт запускается с --size; исходные фотографии не изменяются. Увеличение 200 × 200 до 224 × 224 не добавляет деталей.")
p("По умолчанию загрузчик использует x = RGB / 255 и zc = (xc − μc) / σc, где μ = [0.485, 0.456, 0.406], σ = [0.229, 0.224, 0.225]. Это фиксированные параметры ImageNet; вычисление статистик по val или test не требуется. Для собственной CNN предусмотрен режим unit с диапазоном [0, 1]. Выбор режима нужно сохранить вместе с будущими весами модели [5].")
p("Нормализованные float32-массивы формируются при загрузке, а PNG сохраняются в uint8. Таким образом, нормализация действительно выполняется загрузчиком и не теряется при сохранении изображения. Повторно нормализовать уже подготовленный тензор нельзя.")
pic("quality_examples.png",caption="Рисунок 5 Шесть изображений с наименьшей дисперсией лапласиана и их возрастные метки")
p("Для фотографий вне датасета в части С потребуется выделение лица с сопоставимой обрезкой и тот же порядок масштабирования и нормализации. Аугментации при необходимости добавляются только для train.")

page("Разделение на три выборки")
p("Внутри каждого класса файлы перемешаны генератором NumPy с seed 42. Размеры 70%, 15%, 15% округлены методом наибольших остатков. Доли получаются приблизительными из-за целочисленного количества изображений; ошибка округления в каждом классе меньше одного изображения.")
table(["Категория","Всего","Train","Val","Test"],[
    (c["category"],n(c["retained"]),n(c["train"]),n(c["val"]),n(c["test"])) for c in S["category_counts"]
]+[("Итого",n(S["retained_images"]),n(S["split_counts"]["train"]),n(S["split_counts"]["val"]),n(S["split_counts"]["test"]))],[4.2,3.2,3.2,3.2,3.2])
p("Фактические доли: "+"; ".join(f"{s} — {100*S['split_counts'][s]/S['retained_images']:.3f}%" for s in ("train","val","test"))+".")
pic("split_distribution.png",caption="Рисунок 6 Доли категорий внутри обучающей валидационной и тестовой выборок")
p("Проверено отсутствие пересечений исходных путей, байтовых и пиксельных контрольных сумм. Все семь классов представлены в каждой выборке. После экспорта также проверены контрольные суммы подготовленных PNG и отсутствие их точных совпадений между выборками.")
p("При появлении проверенной таблицы path,person_id можно передать --person-ids. Скрипт использует StratifiedGroupKFold на 20 фолдов и объединяет их в 14/3/3, сохраняя людей целиком. В этом режиме доли и стратификация приближённые, особенно при крупных группах; итог нужно проверить по таблицам. В текущем запуске эта ветвь не использовалась [4].")
p("Тестовые изображения выделены до обучения. Анализ их распределения и технического качества в части А выполнен; в части Б test не используется для подбора архитектуры, порогов или эпох.")

page("Примеры для презентации")
pic("face_examples.png",caption="Рисунок 7 По два воспроизводимо выбранных примера каждой категории")
p("Под фотографиями указаны категории и возрастные метки датасета. Они не являются предсказаниями модели. Примеры выбираются с seed 42, их исходные имена записаны в example_files.csv. Подписи не подтверждают фактический возраст изображённых людей.")
DOC.add_heading("Факты для слайда о данных",2)
p(f"Использован UTKFace: {n(S['image_files'])} полученных изображений, {n(S['retained_images'])} после очистки, семь возрастных категорий. Возраст по меткам — {S['age_min_retained']}–{S['age_max_retained']} лет. Изображения приведены к RGB 224 × 224. Нормализация выполняется при загрузке.")
DOC.add_heading("Факты для слайда о подготовке",2)
p(f"Проверены файлы и разметка, выполнен поиск точных и возможных визуальных копий. Сформированы train / val / test: {n(S['split_counts']['train'])} / {n(S['split_counts']['val'])} / {n(S['split_counts']['test'])}. Дисбаланс классов — {S['imbalance_max_min']:.2f} по отношению наибольшего класса к наименьшему.")
DOC.add_heading("Оговорки для защиты",2)
p("Метки возраста могут содержать ошибки; на границах интервалов это меняет класс. Набор не является репрезентативной выборкой населения. Отсутствие ID не позволяет гарантировать раздельность людей. Источник загрузки — зафиксированная сторонняя копия, условия использования — только некоммерческие исследования. Эти ограничения следует сообщить вместе с будущими метриками.")

page("Запуск и проверка воспроизводимости")
p("Рекомендуемая среда — Python 3.12. Основные зависимости зафиксированы в requirements.txt. Команды выполняются из папки проекта в новом окружении. Для анализа и подготовки не требуются GPU и PyTorch.")
code('python -m venv .venv\n# Windows PowerShell\n.\\.venv\\Scripts\\Activate.ps1\npython -m pip install -r requirements.txt\npython scripts/download_data.py --data data --accept-research-terms\npython scripts/prepare_data.py --input data/raw/UTKFace --output results_initial_new --size 224 --seed 42 --export-images\npython scripts/apply_reviews.py --input results_initial_new --reviews photo_copy_review.csv --output results_new\npython scripts/make_examples.py --raw data/raw/UTKFace --results results_new\npython scripts/verify_pipeline.py\npython scripts/verify_results.py --results results_new\npython scripts/data_loader.py --manifest results_new/manifest.csv --root results_new --split train')
p("Каждую команду вводите одной строкой, даже если Word визуально переносит её. Папка результата должна быть новой или пустой: это защищает от смешивания старых и новых отчётов.")
p("Загрузчик AgeDataset возвращает пару (float32[3,224,224], int64). Метод batches формирует пакеты NumPy. Тот же объект подходит для torch.utils.data.DataLoader после установки PyTorch; базовый загрузчик и нормализация проверены без обучения модели.")
code('import sys\nsys.path.insert(0, "scripts")\nfrom data_loader import AgeDataset\n# Рабочая папка — корень проекта\ndataset = AgeDataset("results_final/manifest.csv", "results_final", "train")\nfor images, labels in dataset.batches(32, shuffle=True, seed=42):\n    print(images.shape, labels.shape)\n    break')
p("Проверки на искусственных изображениях охватывают границы классов, повреждённый файл, ошибочную метку, точные копии, конфликтующие возраста, воспроизводимость разбиения, нормализацию и группировку по известным ID. Они не подменяют фактический анализ UTKFace.")
validation=json.loads((R/"validation.json").read_text(encoding="utf-8"))
p(f"Проверка реальных результатов пройдена: декодированы все {n(validation['prepared_images_decoded'])} подготовленных PNG; размеры и RGB корректны; пересечений точных контрольных сумм между выборками нет; пакеты каждой выборки имеют форму [32,3,224,224]. Протокол — validation.json.")

page("Состав передачи и границы результата")
table(["Пункт части А","Результат и файл"],[
    ("Описание и условия датасета","Паспорт и источник, data/provenance.json, sources/README.txt"),
    ("Количество по каждому возрасту","age_counts.csv, age_distribution.png, таблица в документе"),
    ("Категории и дисбаланс","category_counts.csv, category_distribution.png, summary.json"),
    ("Качество и некорректные данные","audit.csv, issues.csv, quality_distribution.png"),
    ("Дубликаты","exact_duplicates_removed.csv, conflicts_excluded.csv, near_duplicate_candidates.csv"),
    ("Размер и нормализация","Локальные results_final/images, prepare_data.py, data_loader.py"),
    ("Разделение 70/15/15","manifest.csv, train.csv, val.csv, test.csv, split_distribution.png"),
    ("Примеры для презентации","face_examples.png, example_files.csv, рисунок 7"),
    ("Код и воспроизводимость","scripts, requirements.txt, README.txt, validation.json"),
    ("Код в Word","Полный исходный код четырёх основных скриптов в приложениях")
],[6.3,10.7],9)
p("Локальная папка содержит исходный архив, извлечённые изображения и подготовленные PNG. Компактный ZIP передаёт отчёты, таблицы, графики и скрипты, без всех фотографий и библиотек. Загрузка той же копии воспроизводится по фиксированной версии и SHA256.")
p("Результаты относятся к полученному архиву и принятой строгой очистке. Неразобранные визуальные кандидаты остаются ограничением перед обучением. В датасете нет надёжных ID людей и документально подтверждённых возрастов. Отбор изображений нельзя считать гарантией отсутствия ошибок разметки или демографического смещения.")
DOC.add_heading("Источники",2)
sources=[
    ("[1] UTKFace Large Scale Face Dataset. Описание, схема меток и License Claim.","https://susanqq.github.io/UTKFace/"),
    ("[2] Zhang Z., Song Y., Qi H. Age Progression/Regression by Conditional Adversarial Autoencoder. CVPR 2017.","https://arxiv.org/abs/1702.08423"),
    ("[3] py97/UTKFace-Cropped. Сторонняя копия, зафиксированная версия.","https://huggingface.co/datasets/py97/UTKFace-Cropped/tree/e80f21fb21fa3631380c3cb634b79be3ac2f4cba"),
    ("[4] scikit-learn. StratifiedGroupKFold.","https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html"),
    ("[5] Torchvision. Normalize.","https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.Normalize.html"),
    ("[6] Pillow. Image verify и load.","https://pillow.readthedocs.io/en/stable/reference/Image.html")]
for title,url in sources:
    pp=p(title+"\n"+url); pp.paragraph_format.space_after=Pt(5)
    for run in pp.runs: run.font.size=Pt(8.5)
p("Все ссылки проверены 2 декабря 2026 года. Числовые результаты отчёта получены собственным запуском скриптов, а не перенесены из карточек датасета.","Caption")

for i,(file,title) in enumerate((("download_data.py","Загрузка зафиксированной копии"),
                                ("prepare_data.py","Анализ очистка и разделение"),
                                ("apply_reviews.py","Применение проверенных решений по копиям"),
                                ("data_loader.py","Нормализация и загрузка пакетов")),1):
    page(f"Приложение {i} {title}")
    p(f"Полный исходный код scripts/{file}. Отдельный файл входит в архив приложений.")
    code((BASE/"scripts"/file).read_text(encoding="utf-8"))
DOC.core_properties.title="Подготовка данных для определения возрастной категории"
DOC.core_properties.subject="Часть А проекта по машинному обучению"
DOC.core_properties.author="Кирилл"
for root in (DOC._element,DOC.styles._element):
    for border in list(root.xpath(".//w:pBdr")):
        border.getparent().remove(border)
output=BASE/"Часть_А_Возрастные_категории.docx"
DOC.save(output)
print(output)
