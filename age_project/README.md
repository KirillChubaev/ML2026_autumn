# Определение возрастной категории по фотографии

Учебный проект: подготовка UTKFace, обучение и сравнение ResNet18/MobileNetV2,
тестирование и локальное приложение на Python/PyTorch.

## Результат

Подготовлено 22 909 изображений. Train/validation/test: 16 036 / 3 438 / 3 435.
Сравнены шесть базовых вариантов и дообучение ResNet18. Итоговый test:
**accuracy 58,75%; macro-F1 0,515; balanced accuracy 53,54%**.
Внешняя демонстрация: один верный ответ из трёх новых портретов; это не оценка
точности на всех новых фотографиях. Надёжных ID людей нет.

## Быстрый запуск на Windows

1. Установите Python 3.12 x64 с pip, Python Launcher и Tcl/Tk (Tkinter).
2. Откройте папку `age_project` и запустите `Setup_Windows.cmd`.
   Для установки библиотек нужен интернет. Дождитесь успешного завершения.
3. Запустите `Start_Demo.cmd`, дождитесь «Модель готова» и выберите фотографию.

Те же действия вручную из **cmd**, находясь в корне `age_project`:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe bc\demo\app.py
```

Для предсказаний UTKFace, кэш признаков, CUDA и повторное обучение не нужны.
После установки библиотек обработка полностью локальная, интернет не требуется.
Не переносите готовую `.venv` между компьютерами; создайте её на новом месте.
Если установка завершилась ошибкой, сохраните текст ошибки; запуск после
неуспешной установки не гарантируется. Отдельная программа `.exe` не собрана.

На Linux/macOS используйте обычное окружение Python с Tkinter и CPU-версией
PyTorch; `.cmd` предназначены для Windows. Эти платформы отдельно не проверялись.
Если вылезает ошибка: " "py" не является внутренней или внешней
командой, исполняемой программой или пакетным файлом.
Setup failed. Read the error above. Python 3.12 x64 with Tkinter is required."
Это значит, что Windows не находит Python Launcher — команду py. Сам Python при этом может быть установлен.

Открой командную строку в папке age_project и проверь:
```python --version```
Затем запусти команды:

```python -m venv .venv```

```.venv\Scripts\python.exe -m pip install -r requirements.txt```
## Демо

Файлы находятся в `bc/external`:
- `pettit_2024.jpg`: ожидается 65+, модель отвечает 65+;
- `koch_2023.jpg`: ожидается 31–44, модель ошибочно отвечает 13–17;
- `ayers_2024.jpg`: ожидается 31–44, модель ошибочно отвечает 13–17.

Возрастная метка относится к дате фотографии. Высокая оценка не гарантирует
верный возраст. При полном портрете оставьте режим обрезанного лица выключенным.

CLI из корня проекта после активации окружения:

```bat
python bc/scripts/inference.py bc/external/pettit_2024.jpg
```

## Структура

```text
age_project/
  README.md, requirements.txt, .gitignore
  Setup_Windows.cmd, Start_Demo.cmd
  scripts/                    подготовка, аудит и восстановление PNG
  data/provenance.json         источник и хеш датасета
  photo_copy_review.csv        сохранённые решения по копиям
  results_final/              результаты А и фиксированный манифест
  bc/
    scripts/                  модели, обучение, оценка и инференс
    demo/app.py               интерфейс Tkinter
    models/                   итоговый .pt, YuNet ONNX и его лицензия
    data/                     окончательный манифест Б/С и протокол
    results/                  эпохи, метрики, все предсказания, графики
    external/                 три новых портрета и сведения об источниках
    sources/                  ссылки и лицензии компонентов
  docs/                       три отчёта, схема, исторические инструкции
  research_report/            исходник сборки единого отчёта
```

Промежуточные модели, библиотеки, кэши, временные проверки и все изображения
UTKFace не входят в репозиторий. Итоговый `best_age_model.pt` включён целиком;
для него Git LFS не требуется. Размер каждого файла меньше 100 МиБ.
Исторические README в `docs` описывают рабочую среду эксперимента;
для этой чистой поставки используйте **этот README**.

## Повторное получение подготовленных изображений

Для обучения нужны исходные фотографии UTKFace. Условия их использования
приведены в `DATA_AND_COMPONENTS.md`. Следующие команды вводятся из корня
проекта в cmd после установки зависимостей:

```bat
.venv\Scripts\activate
python scripts/download_data.py --data data --accept-research-terms
python scripts/restore_images.py
```

Скрипт загрузки проверяет закреплённый SHA256. `restore_images.py` читает
сохранённый `results_final/manifest.csv`, проверяет исходные файлы и восстанавливает
только нужные RGB PNG 224×224 по прежним `prepared_path`. Таблицы, метки и
разбиение не меняются. При повторном запуске уже имеющиеся PNG проверяются.
Если зеркало недоступно, нужна та же исходная копия, описанная в provenance.json.

`prepared_path` может содержать имя старой выборки А. Реальную роль файла
в обучении Б/С задаёт **split в bc/data/manifest.csv**, а не имя физической папки.

## Повторное обучение

Существующие результаты не перезаписывайте. После восстановления данных,
из корня проекта с активированным окружением:

```bat
cd bc
python scripts/new_experiment.py --name bc_repeat_01
cd ../bc_repeat_01
python scripts/prepare_experiment.py
python scripts/run_baselines.py
python scripts/fine_tune.py --checkpoint models/resnet18_mlp_weighted.pt --epochs 3
python scripts/select_model.py
python scripts/evaluate_model.py
python scripts/download_demo_assets.py
python scripts/evaluate_external.py
python scripts/make_figures.py
python scripts/verify_bc.py
```

Выбор модели и температуры выполняется по val до test. Для поиска новых
улучшений требуется новый независимый финальный тест; прежний test уже открыт.
`verify_bc.py` проверяет также кэш и базовые модели, поэтому предназначен для
конца полного повторного обучения, а не для проверки скачанного приложения.

Для повторения первоначальной очистки А используйте команды из
`docs/README_A_original.txt` с новыми папками результатов. Таблица визуальных
решений включена; повторное применение решений не является новым осмотром.

## Что сохранено из исследования

- `results_final/summary.json`, CSV и графики — аудит и очистка А;
- `bc/data/protocol.json`, `manifest.csv` — состав и правила разбиения Б/С;
- `bc/results/experiments/*` — параметры и реальные журналы семи запусков;
- `bc/results/test_predictions.csv/.npz` — все ответы итогового test;
- `bc/results/selected_model.json` — выбор до test и SHA256 весов;
- `bc/results/metadata_note.json` — уточнение patience: в старых метаданных 8,
  фактический цикл дообучения использовал 2; веса и метрики не изменялись;
- `docs/` — отчёты с объяснениями и подготовкой к защите.

## Публикация в ML2026_autumn

Распакуйте ZIP и скопируйте **папку age_project из этого комплекта** в клон
`KirillChubaev/ML2026_autumn`. Старую рабочую папку с библиотеками и кэшем
оставьте отдельно. Не кладите ZIP вместо распакованных файлов.
Из корня клонированного `ML2026_autumn`:

```bash
git add age_project
git status
git diff --cached --stat
git commit -m "Add age category classification project"
git push
```

Не включайте исходную рабочую папку `age_project` повторно поверх чистого
комплекта. Вложенный `.gitignore` уже исключает будущие кэши и датасет.
Если в родительском репозитории есть дополнительные правила игнорирования,
проверьте, что `age_project/bc/models/best_age_model.pt` попал в `git status`.

SHA256 переданных файлов записаны в `PACKAGE_FILES_SHA256.json`.
Автоматическая замена переводов строк отключена в `.gitattributes`, чтобы
сохранять контрольные суммы CSV и записей эксперимента.
