"""Build one self-contained Colab from the existing generator and QC worker."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
original = json.loads((ROOT/'notebooks/russian_commands_dataset_colab.ipynb').read_text(encoding='utf-8'))

def cell(text, kind='code'):
    out = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    if kind == 'code': out.update(execution_count=None, outputs=[])
    return out

def old(i):
    c = original['cells'][i]
    return cell(''.join(c['source']), c['cell_type'])

worker = (ROOT/'scripts/dataset_worker.py').read_text(encoding='utf-8')
extension = (ROOT/'scripts/dataset_extensions.py').read_text(encoding='utf-8')
worker = worker.replace("exec(Path(__file__).with_name('dataset_extensions.py').read_text(encoding='utf-8'))", extension)
cells = [cell('''# Расширение русских команд: генерация, очистка и объединение

Один блокнот вместо генератора и ручной очистки. **5000 новых WAV для каждой из 6 команд + 10000 новых unknown + 1000 background.** Старый датасет и принятые реальные записи добавляются сверху. Количества относятся к успешно прошедшим фильтр записям, а не попыткам синтеза.

После обрезки только краевой тишины речь должна длиться **0,35–2,60 с**, включая оставленные поля по 150 мс. Это применяется и к unknown, и к импортируемой речи. Содержимое фразы до лимита не обрезается. Background не проходит речевой фильтр. Неудачный синтез повторяется до 20 раз с изменёнными параметрами; при исчерпании попыток ячейка сообщает ошибку, экспорт неполного набора блокируется.

Новые примеры распределены 70/15/15% по train/val/test. Внутри каждой выборки 20% Silero и 80% XTTS. Каждый пятый XTTS-пример в train использует ваш голос (560 на команду и 1120 unknown). Реальные записи и клоны имеют общую группу `human:sergey` и находятся только в train. Будущие записи для теста сюда не загружайте. Синтетический test проверяет отложенные голоса; будущий тест с вашим голосом проверит новые сессии известного диктора.

Загрузите на Google Drive подготовленный `sergey_training_bundle.zip` и архив старого датасета. Укажите пути ниже, включите GPU и выполняйте ячейки сверху вниз. Colab не видит локальный диск D:. Сам блокнот содержит весь служебный код.
''', 'markdown'), old(1), old(2), cell('''# Пути входных архивов и выходной версии
from google.colab import drive
drive.mount('/content/drive')
OUTPUT_PARENT = Path('/content/drive/MyDrive/russian_commands')
DATASET_NAME = 'russian_commands_v002_expanded'
ROOT = OUTPUT_PARENT / DATASET_NAME
ROOT.mkdir(parents=True, exist_ok=True)
BUNDLE = OUTPUT_PARENT / 'background_sources'
REAL_ZIP = OUTPUT_PARENT / 'sergey_training_bundle.zip'
OLD_ZIP = OUTPUT_PARENT / 'russian_commands_v001_clean_manual_with_aug.zip'
# Чтобы сознательно пропустить старый датасет: OLD_ZIP = None

def unpack_dataset(archive, folder):
    if not Path(archive).is_file(): raise FileNotFoundError(archive)
    digest = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
    folder = Path('/content/inputs') / (folder + '_' + digest[:12])
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (folder / member.filename).resolve()
            if not target.is_relative_to(folder.resolve()): raise ValueError('Unsafe ZIP path')
            if (member.external_attr >> 16) & 0o170000 == 0o120000: raise ValueError('ZIP symlink')
        z.extractall(folder)
    matches = [p for p in folder.rglob('manifest.jsonl')
               if (p.parent/'labels.json').is_file() and (p.parent/'splits'/'train.jsonl').is_file()]
    if len(matches) != 1: raise ValueError(f'Expected one manifest.jsonl: {matches}')
    return matches[0].parent, digest

REAL_ROOT, real_hash = unpack_dataset(REAL_ZIP, 'real')
OLD_ROOT, old_hash = unpack_dataset(OLD_ZIP, 'old') if OLD_ZIP else (None, None)
refs = json.loads((REAL_ROOT/'references.json').read_text(encoding='utf-8'))
# References are retained with the dataset; stable paths allow resume across sessions.
REF_ROOT = ROOT/'sources'/'voice_references'
REF_ROOT.mkdir(parents=True, exist_ok=True)
for name in refs:
    source = (REAL_ROOT/name).resolve()
    if not source.is_relative_to(REAL_ROOT.resolve()): raise ValueError('Unsafe reference path')
    if (REF_ROOT/name).exists() and hashlib.sha256((REF_ROOT/name).read_bytes()).digest() != hashlib.sha256(source.read_bytes()).digest():
        raise ValueError('References changed: use a new DATASET_NAME')
    shutil.copy2(source, REF_ROOT/name)
CONFIG = {
    'seed': 20260913, 'split_seed': 20260907,
    'per_command': 5000, 'unknown_count': 10000, 'background_count': 1000,
    'silero_fraction': .20, 'background_seconds': 2.5,
    'min_seconds': .35, 'max_seconds': 2.60, 'margin_ms': 150, 'max_attempts': 20,
    'silero_revision': 'd9355348e2781dc8fa25a135d1602c530afae24c',
    'real_dataset': str(REAL_ROOT), 'old_dataset': str(OLD_ROOT) if OLD_ROOT else None,
    'real_archive_sha256': real_hash, 'old_archive_sha256': old_hash,
    'clone_references': [str(REF_ROOT/name) for name in refs],
}
CONFIG_PATH = Path('/content/ru_tts_config.json')
CONFIG_PATH.write_text(json.dumps(CONFIG, ensure_ascii=False, indent=2), encoding='utf-8')
print('Результат:', ROOT)
print('Реальные записи:', json.loads((REAL_ROOT/'preparation_report.json').read_text(encoding='utf-8')))
'''), cell("WORKER = Path('/content/ru_dataset_tools.py')\nWORKER.write_text(" + repr(worker) + ", encoding='utf-8')\n(ROOT/'code').mkdir(exist_ok=True)\nshutil.copy2(WORKER, ROOT/'code'/'dataset_tools.py')\ndef task(action, *args):\n    run([PYTHON, WORKER, action, '--root', ROOT, *args])\ntask('plan', '--config', CONFIG_PATH)\n")]
cells.extend([old(8), old(9), cell(''.join(original['cells'][10]['source']).replace("BACKGROUND_MODE='zip_path'", "BACKGROUND_MODE='download'"))])
cells.append(cell('''## XTTS и проба

XTTS использует [CPML](https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt). Следующая ячейка подтверждает условия в среде запуска. Клонирование использует подготовленные референсы через `speaker_wav`: [документация XTTS](https://coqui-tts.readthedocs.io/en/latest/models/xtts.html).

Прослушайте реальные референсы и пробу: фильтр длительности не распознаёт неправильные слова или повторы внутри допустимого окна.
''', 'markdown'))
cells.extend([old(14), cell("from IPython.display import Audio, display\nfor name in refs:\n    display(Audio(filename=str(REF_ROOT/name)))\n"), old(16), old(17)])
cells.append(cell('''## Полная генерация и проверка

Выполните обе TTS-ячейки и генерацию фонов. Прогресс сохраняется на Drive; после обрыва повторите запуск с теми же настройками. Не меняйте входные архивы или пороги внутри одной версии.

Итоговая проверка требует точные новые количества и отсутствие пересечения групп. Импорт старого датасета сохраняет его split. Дубликаты, неподходящие длительности, повреждённые файлы и конфликты групп исключаются с причинами в `import_excluded.jsonl`. Новые и старые отрицательные тексты/фоновые группы используют прежний seed разделения. Импорт не увеличивает число новых TTS-примеров. Итоговые количества находятся в `quality_report.json`.
''', 'markdown'))
cells.extend([old(19), old(20), old(21), old(23)])
cells.append(cell('''## Экспорт

Обучение: `splits/train.jsonl`; выбор модели: `splits/val.jsonl`; синтетическая проверка: `splits/test.jsonl`. Не собирайте WAV рекурсивно: `sources/` содержит референсы и кэш, не отдельные обучающие примеры.
''', 'markdown'))
cells.append(cell('''report = json.loads((ROOT/'quality_report.json').read_text(encoding='utf-8'))
if not report.get('complete'): raise RuntimeError('Датасет ещё не готов')
print(json.dumps(report, ensure_ascii=False, indent=2))
archive = shutil.make_archive(str(ROOT), 'zip', root_dir=ROOT.parent, base_dir=ROOT.name)
print('Архив сохранён на Drive:', archive)
'''))
notebook = dict(cells=cells, metadata=original['metadata'], nbformat=4, nbformat_minor=5)
for i, c in enumerate(cells): c['id'] = f'expanded-{i:03d}'
dest = ROOT/'notebooks/russian_commands_expanded_colab.ipynb'
dest.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(dest)
