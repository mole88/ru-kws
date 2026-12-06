"""Self-contained dataset worker embedded in the Colab notebook."""
import argparse
import collections
import csv
import hashlib
import html
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ['MPLBACKEND'] = 'Agg'
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SPLITS = ('train', 'val', 'test')
COMMANDS = {
    'next': 'Дальше', 'back': 'Назад', 'repeat': 'Повторить',
    'start_timer': 'Запустить таймер', 'stop_timer': 'Остановить таймер',
    'time_left': 'Сколько осталось',
}
SILERO_VOICES = {'train': ['aidar', 'baya', 'eugene'], 'val': ['kseniya'], 'test': ['xenia']}
XTTS_VOICES = {
    'train': ['Claribel Dervla', 'Daisy Studious', 'Gracie Wise', 'Tammie Ema',
              'Alison Dietlinde', 'Ana Florence', 'Annmarie Nele',
              'Andrew Chipper', 'Badr Odhiambo', 'Dionisio Schuyler',
              'Royston Min', 'Viktor Eka', 'Abrahan Mack', 'Adde Michal'],
    'val': ['Asya Anara', 'Baldur Sanjin', 'Craig Gutsy'],
    'test': ['Brenda Stern', 'Gitta Nikolina', 'Damien Black'],
}

def stable(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]

def save_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    tmp.replace(path)

def split_counts(n):
    train = int(n * .7); val = int(n * .15)
    return dict(train=train, val=val, test=n-train-val)

def negative_phrases():
    # No target phrases embedded in negatives, and no synonym of an intended command.
    hard = ['Таймер', 'Запустить', 'Остановить', 'Сколько', 'Осталось',
            'Дальний', 'Дальняя', 'Задание', 'Награда', 'Повторение', 'Повторный',
            'Запуск', 'Остановка', 'Остаток', 'Вчера', 'Завтра', 'Слева', 'Справа',
            'Впереди', 'Налево', 'Направо', 'Высоко', 'Низко', 'Близко',
            'Запустить музыку', 'Запустить программу', 'Запустить двигатель',
            'Запустить приложение', 'Остановить запись', 'Остановить музыку',
            'Остановить машину', 'Остановить загрузку', 'Сколько времени',
            'Сколько стоит', 'Сколько минут', 'Сколько человек', 'Сколько шагов',
            'Таймер сломался', 'Таймер на столе', 'Таймер очень тихий',
            'Это новый таймер', 'Где лежит таймер', 'Батарейка села',
            'Осталось немного', 'Осталось молоко', 'Осталось три яблока',
            'Началась музыка', 'Закончилась запись', 'Повторение материала',
            'Новый запуск', 'Долгая остановка', 'Дальняя дорога', 'Задняя дверь',
            'Нужно купить таймер', 'Здесь нет таймера', 'Проверь батарейку',
            'Закрой окно', 'Открой дверь', 'Включи свет', 'Выключи лампу']
    objects = ['книга', 'чашка', 'ложка', 'тарелка', 'лампа', 'ручка', 'коробка',
               'тетрадь', 'сумка', 'бутылка', 'кастрюля', 'сковорода', 'ваза', 'игрушка']
    ordinary = [f'{obj.capitalize()} {place}' for obj in objects for place in
                ['на столе', 'у окна', 'на полке', 'в комнате', 'рядом с дверью']]
    ordinary += [f'{who} {action}' for who in ['Мама', 'Папа', 'Сестра', 'Брат', 'Подруга', 'Сосед']
                 for action in ['читает книгу', 'пьёт чай', 'готовит суп', 'моет посуду',
                                'смотрит фильм', 'слушает радио', 'работает дома', 'идёт гулять']]
    ordinary += ['Сегодня идёт дождь', 'На улице холодно', 'Вода уже горячая',
                 'Мне нравится эта песня', 'Телефон лежит на столе', 'Я скоро вернусь',
                 'До встречи', 'Доброе утро', 'Большое спасибо', 'Приятного аппетита']
    result = {'hard': sorted(set(hard)), 'ordinary': sorted(set(ordinary))}
    for phrases in result.values():
        for text in phrases:
            assert not any(cmd.lower() in text.lower() for cmd in COMMANDS.values()), text
    return result

def plan(root, cfg):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    cfg = dict(cfg, schema_version=1, commands=COMMANDS,
               silero_voices=SILERO_VOICES, xtts_voices=XTTS_VOICES)
    target = root/'generation_config.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8')) != cfg:
        raise ValueError('Конфигурация отличается. Используйте новое имя DATASET_NAME, чтобы не смешать версии.')
    save_json(target, cfg)
    save_json(root/'labels.json', {k:i for i,k in enumerate([*COMMANDS, 'unknown', 'background'])})
    save_json(root/'splits'/'speaker_groups.json', {'silero': SILERO_VOICES, 'xtts': XTTS_VOICES})
    text_pools = {}
    for kind, texts in negative_phrases().items():
        texts = sorted(texts, key=lambda x: stable([cfg.get('split_seed', cfg['seed']), kind, x]))
        counts = split_counts(len(texts)); start = 0
        for split, count in counts.items():
            text_pools.setdefault(split, {})[kind] = texts[start:start+count]; start += count
    save_json(root/'splits'/'negative_texts.json', text_pools)
    rows = []
    for label, n in [(label,cfg['per_command']) for label in COMMANDS] + [('unknown',cfg['unknown_count'])]:
        for split, count in split_counts(n).items():
            silero_n = round(count * cfg['silero_fraction'])
            for engine, engine_n in [('silero', silero_n), ('xtts', count-silero_n)]:
                voices = (SILERO_VOICES if engine == 'silero' else XTTS_VOICES)[split]
                for index in range(engine_n):
                    seed = int(stable([cfg['seed'],label,split,engine,index])[:8],16)
                    rng = random.Random(seed)
                    kind = ('hard' if index % 2 == 0 else 'ordinary') if label == 'unknown' else 'command'
                    text = rng.choice(text_pools[split][kind]) if label == 'unknown' else COMMANDS[label]
                    voice = voices[index % len(voices)]
                    clone = engine == 'xtts' and split == 'train' and index % 5 == 0 and cfg.get('clone_references')
                    if clone: voice = 'sergey'
                    punctuation = rng.choice(['.', '!', '?']) if label == 'time_left' else rng.choice(['.', '!'])
                    spec = dict(engine=engine, label=label, split=split, voice=voice,
                        speaker_group=('human:sergey' if clone else f'{engine}:{voice}'), text=text+punctuation,
                        text_group=stable(text.lower()), negative_kind=kind, seed=seed, index=index,
                        synthesis=dict(rate=rng.choice(['slow','medium','fast']),
                                       pitch=rng.choice(['low','medium','high']),
                                       speed=round(rng.uniform(.9,1.1),6),
                                       temperature=round(rng.uniform(.6,.8),4)),
                        gain_db=round(rng.uniform(-5,1),4))
                    if clone: spec['clone_references'] = cfg['clone_references']
                    spec['id'] = engine+'_'+stable(spec)[:24]
                    rows.append(spec)
    rows.sort(key=lambda x:(x['index'], x['label'], x['split'], x['engine']))
    save_jsonl(root/'generation_plan.jsonl', rows)
    print('План TTS:', len(rows), dict(collections.Counter(r['label'] for r in rows)), flush=True)
    return rows

def load_audio(path):
    y, sr = sf.read(path, dtype='float32', always_2d=True)
    # Mean channels; all bundled files are mono.
    y = y.mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr,16000); y = resample_poly(y,16000//g,sr//g)
    return y.astype('float32')

def download_sources(bundle, metadata_file):
    import urllib.request
    import io
    from concurrent.futures import ThreadPoolExecutor
    bundle=Path(bundle); bundle.mkdir(parents=True,exist_ok=True)
    rows=read_jsonl(metadata_file)
    def get(url):
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url,timeout=60) as response: return response.read()
            except Exception:
                if attempt==3: raise
                time.sleep(attempt+1)
    def one(src):
        dest=bundle/src['path']; dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            raw=get(src['url'])
            y,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
            y=y.mean(axis=1); g=math.gcd(sr,16000)
            y=resample_poly(y,16000//g,sr//g)
            tmp=dest.with_suffix('.tmp.wav'); sf.write(tmp,y,16000,subtype='PCM_16'); tmp.replace(dest)
        check_audio(load_audio(dest),False)
        return dict(src,sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    with ThreadPoolExecutor(max_workers=4) as pool: downloaded=list(pool.map(one,rows))
    save_jsonl(bundle/'sources.jsonl',downloaded)
    base=rows[0]['url'].split('/audio/')[0]
    (bundle/'ESC_LICENSE.txt').write_bytes(get(base+'/LICENSE'))
    print('Фоновых источников загружено:',len(downloaded),flush=True)

def check_audio(y, speech=True):
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError('Empty/nonfinite audio')
    if speech and not .15 <= len(y)/16000 <= 8:
        raise ValueError(f'Suspicious speech duration: {len(y)/16000:.2f}s')
    if speech and float(np.sqrt(np.mean(y.astype('float64')**2))) < 1e-5:
        raise ValueError('Almost silent TTS')

def commit_audio(root, spec, y, extra):
    cfg = json.loads((Path(root)/'generation_config.json').read_text(encoding='utf-8'))
    y, trim = clean_audio(y, spec['label'], cfg)
    extra = dict(extra, **trim)
    check_audio(y, spec['label'] != 'background')
    path = Path(root)/'audio'/spec['engine']/f"{spec['id']}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(y)))
    correction = min(1., .98/max(peak,1e-12))
    y = y * correction
    tmp = path.with_suffix('.tmp.wav'); sf.write(tmp,y,16000,subtype='PCM_16'); tmp.replace(path)
    row = dict(spec, **extra, path=path.relative_to(root).as_posix(), sample_rate=16000,
               duration_s=len(y)/16000, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               peak_limiter_gain=correction, qc='edge_trim_and_duration_filter', listening_reviewed=False)
    save_json(Path(root)/'records'/f"{spec['id']}.json",row)
    return row

def completed(root, spec):
    record = Path(root)/'records'/f"{spec['id']}.json"
    if not record.exists(): return False
    try:
        row = json.loads(record.read_text(encoding='utf-8'))
        path = Path(root)/row['path']
        return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
    except (ValueError, KeyError, OSError): return False

def generate_tts(root, engine, limit=0):
    import torch
    import librosa
    root = Path(root)
    cfg = json.loads((root/'generation_config.json').read_text(encoding='utf-8'))
    print(f'{engine}: reading generation plan and checking saved WAVs before GPU loading', flush=True)
    candidates = [r for r in read_jsonl(root/'generation_plan.jsonl') if r['engine']==engine]
    todo = []
    started = last_log = time.monotonic()
    print(f'{engine}: checking {len(candidates)} records', flush=True)
    for index, spec in enumerate(candidates, 1):
        if not completed(root, spec): todo.append(spec)
        now = time.monotonic()
        if index == 1 or index % 100 == 0 or now-last_log >= 10 or index == len(candidates):
            print(f'{engine}: checked {index}/{len(candidates)}, ready={index-len(todo)}, pending={len(todo)}, elapsed={(now-started)/60:.1f} min', flush=True)
            last_log = now
    print(f'{engine}: verification finished; pending={len(todo)}; loading model next', flush=True)
    if limit: todo = todo[:limit]
    if not todo:
        print(engine, ': всё уже сгенерировано.', flush=True); return
    torch.set_num_threads(2)
    if engine == 'silero':
        model, _ = torch.hub.load('snakers4/silero-models:'+cfg['silero_revision'],
            'silero_tts', language='ru', speaker='v5_5_ru', trust_repo=True)
        model.to(torch.device('cpu'))
    else:
        from TTS.api import TTS
        if not torch.cuda.is_available():
            raise RuntimeError('Для массового XTTS включите GPU в настройках Colab.')
        tts = TTS('tts_models/multilingual/multi-dataset/xtts_v2').to('cuda')
        missing = {r['voice'] for r in todo if not r.get('clone_references')} - set(tts.speakers)
        if missing: raise ValueError(f'Нет встроенных голосов: {missing}')
    import importlib.metadata as md
    versions = {p: md.version(p) for p in ['torch','torchaudio','numpy','coqui-tts','transformers','librosa']}
    save_json(root/'runtime'/f'{engine}_versions.json', versions)
    begin = time.perf_counter(); failed = 0
    for i, spec in enumerate(todo):
        err = None
        for attempt in range(cfg.get('max_attempts', 20)):
            seed = (spec['seed'] + attempt) % (2**32)
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            try:
                t0 = time.perf_counter()
                if engine == 'silero':
                    syn = dict(spec['synthesis'])
                    if attempt:
                        syn.update(rate=random.choice(['slow','medium','fast']), pitch=random.choice(['low','medium','high']), speed=random.uniform(.90,1.15))
                    parent = stable(['v5_5_ru',cfg['silero_revision'],spec['voice'],spec['text'],syn['rate'],syn['pitch']])
                    cache = root/'sources'/'tts_cache'/f'{parent}.wav'
                    if not cache.exists():
                        ssml = f'<speak><prosody rate="{syn["rate"]}" pitch="{syn["pitch"]}">{html.escape(spec["text"])}</prosody></speak>'
                        with torch.inference_mode():
                            raw = model.apply_tts(ssml_text=ssml,speaker=spec['voice'],sample_rate=48000)
                        y = resample_poly(raw.detach().cpu().numpy(),1,3).astype('float32')
                        check_audio(y)
                        cache.parent.mkdir(parents=True,exist_ok=True)
                        tmp=cache.with_suffix('.tmp.wav'); sf.write(tmp,y,16000,subtype='PCM_16'); tmp.replace(cache)
                    y = load_audio(cache)
                    y = librosa.effects.time_stretch(y, rate=syn['speed'])
                    extra = dict(parent_id=parent, parent_path=cache.relative_to(root).as_posix(),
                        sample_kind='augmented_tts', native_sample_rate=48000, model='v5_5_ru')
                else:
                    with torch.inference_mode():
                        speaker_args = ({'speaker_wav': spec['clone_references']} if spec.get('clone_references') else {'speaker': spec['voice']})
                        raw = tts.tts(text=spec['text'],**speaker_args,language='ru',
                            split_sentences=False, speed=(spec['synthesis']['speed'] if not attempt else random.uniform(.9,1.15)),
                            temperature=spec['synthesis']['temperature'])
                    y = resample_poly(np.asarray(raw,dtype='float32'),2,3)
                    extra = dict(parent_id=spec['id'], sample_kind='tts', native_sample_rate=24000, model='xtts_v2')
                y *= 10**(spec['gain_db']/20)
                commit_audio(root,spec,y,dict(extra,actual_seed=seed,attempt=attempt,
                    synthesis_seconds=time.perf_counter()-t0))
                err = None; break
            except Exception as exc:
                err = repr(exc)
                with (root/'generation_errors.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(dict(id=spec['id'],engine=engine,attempt=attempt,error=err),ensure_ascii=False)+'\n')
                if 'out of memory' in str(exc).lower():
                    raise
        if err:
            failed += 1
            print('FAILED',spec['id'],err,flush=True)
            if failed >= 5: raise RuntimeError('Пять ошибок TTS; смотрите generation_errors.jsonl.')
        if (i+1)%10==0 or i==0 or i+1==len(todo):
            elapsed=time.perf_counter()-begin
            print(f'{engine}: {i+1}/{len(todo)}, errors={failed}, elapsed={elapsed/60:.1f} min, ETA={(elapsed/(i+1)*(len(todo)-i-1))/60:.1f} min',flush=True)
    if failed: raise RuntimeError(f'{failed} записей не созданы. Повторите ячейку: готовые будут пропущены.')

def generate_background(root, bundle):
    root=Path(root); bundle=Path(bundle)
    cfg=json.loads((root/'generation_config.json').read_text(encoding='utf-8'))
    source_rows=read_jsonl(bundle/'sources.jsonl')
    selected=[r for r in source_rows if r['use_as_negative']]
    if len(selected)<3: raise ValueError('Нужно минимум три независимых источника.')
    # Freeze choices before cropping. Same original recording stays in one split.
    fingerprint=stable(selected)
    freeze=root/'splits'/'background_selection.json'
    if freeze.exists() and json.loads(freeze.read_text())['fingerprint']!=fingerprint:
        raise ValueError('Изменён отбор фоновых источников. Используйте новую версию датасета.')
    save_json(freeze,dict(fingerprint=fingerprint))
    groups=sorted({r['source_group'] for r in selected},key=lambda x:stable([cfg.get('split_seed', cfg['seed']),x]))
    mapping={}; pos=0
    for split,count in split_counts(len(groups)).items():
        for group in groups[pos:pos+count]: mapping[group]=split
        pos+=count
    if set(mapping.values())!=set(SPLITS): raise ValueError('Слишком мало групп для трёх выборок.')
    save_json(root/'splits'/'background_groups.json',mapping)
    imported=[]
    for src in selected:
        source=bundle/src['path']
        if not source.is_file(): raise FileNotFoundError(source)
        if hashlib.sha256(source.read_bytes()).hexdigest()!=src['sha256']:
            raise ValueError('Изменён исходный фон: '+str(source))
        dest=root/'sources'/'background'/f"{src['id']}.wav"
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest()!=src['sha256']:
            shutil.copy2(source,dest)
        imported.append(dict(src,path=dest.relative_to(root).as_posix(),split=mapping[src['source_group']]))
    save_jsonl(root/'sources'/'background_manifest.jsonl',imported)
    for name in ['ESC_LICENSE.txt','README.txt','esc_revision.txt']:
        if (bundle/name).exists():
            target=root/'sources'/name; target.parent.mkdir(exist_ok=True); shutil.copy2(bundle/name,target)
    nframes=round(cfg['background_seconds']*16000)
    cache={}
    for split,count in split_counts(cfg['background_count']).items():
        pools=collections.defaultdict(list)
        for r in imported:
            if r['split']==split: pools[r['category']].append(r)
        categories=sorted(pools)
        for i in range(count):
            seed=int(stable([cfg['seed'],'background',split,i])[:8],16)
            rng=np.random.default_rng(seed)
            spec=dict(id='background_'+stable([fingerprint,split,i,cfg['seed']])[:24],
                label='background',engine='background',split=split,seed=seed,text=None,
                speaker_group=None,index=i)
            if completed(root,spec): continue
            if i%10==0:
                # Quiet microphone-like noise, rather than 100 byte-identical silent WAVs.
                y=rng.normal(0,10**(rng.uniform(-80,-60)/20),nframes).astype('float32')
                extra=dict(category='near_silence',source_group=f'generated:{split}',
                    parent_id=spec['id'],sample_kind='procedural_noise',source_offset_s=None)
            else:
                cat=categories[i%len(categories)]
                src=pools[cat][int(rng.integers(len(pools[cat])))]
                if src['id'] not in cache: cache[src['id']]=load_audio(root/src['path'])
                raw=cache[src['id']]
                if len(raw)<nframes: raise ValueError('Фоновый источник короче окна: '+src['path'])
                start=int(rng.integers(len(raw)-nframes+1))
                y=raw[start:start+nframes].copy()
                rms=float(np.sqrt(np.mean(y.astype('float64')**2)))
                db=float(rng.uniform(-40,-12))
                if rms>1e-8: y*=min(10**(db/20)/rms,10)
                extra=dict(category=cat,source_group=src['source_group'],parent_id=src['id'],
                    sample_kind='source_crop',source_offset_s=start/16000,target_rms_dbfs=db,
                    source_url=src.get('url',''),source_license=src.get('license',''))
            commit_audio(root,spec,y,extra)
    print('Background готов:',cfg['background_count'],flush=True)

def finalize(root):
    root=Path(root)
    save_json(root/'quality_report.json',dict(complete=False,note='Validation in progress or failed'))
    cfg=json.loads((root/'generation_config.json').read_text(encoding='utf-8'))
    expected={**{label:split_counts(cfg['per_command']) for label in COMMANDS},
              'unknown':split_counts(cfg['unknown_count']),'background':split_counts(cfg['background_count'])}
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((root/'records').glob('*.json'))]
    assert len({r['id'] for r in rows})==len(rows)
    plans=read_jsonl(root/'generation_plan.jsonl')
    expected_ids={r['id'] for r in plans}
    actual_tts_ids={r['id'] for r in rows if r['engine']!='background'}
    if actual_tts_ids-expected_ids: raise ValueError('В каталоге есть записи от другого плана.')
    counts=collections.Counter((r['label'],r['split']) for r in rows)
    problems=[]
    for label,split_map in expected.items():
        for split,n in split_map.items():
            if counts[label,split]!=n: problems.append(f'{label}/{split}: {counts[label,split]} вместо {n}')
    maps={key:collections.defaultdict(set) for key in ['speaker_group','parent_id','source_group','sha256']}
    negative_texts=collections.defaultdict(set)
    for row in rows:
        path=root/row['path']; y=load_audio(path); info=sf.info(path)
        if info.samplerate!=16000 or info.channels!=1 or info.subtype!='PCM_16':
            raise ValueError('Неверный формат: '+str(path))
        check_audio(y,row['label']!='background')
        validate_duration(y, row['label'], cfg)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']: raise ValueError('Изменён WAV: '+str(path))
        for key, groups in maps.items():
            if row.get(key): groups[row[key]].add(row['split'])
        if row['label']=='unknown': negative_texts[row['text_group']].add(row['split'])
    for key,groups in {**maps,'negative_text':negative_texts}.items():
        overlap=[g for g,splits in groups.items() if len(splits)>1]
        if overlap: raise ValueError(f'Утечка между выборками ({key}): {overlap[:5]}')
    save_jsonl(root/'manifest.jsonl',rows)
    for split in SPLITS: save_jsonl(root/'splits'/f'{split}.jsonl',[r for r in rows if r['split']==split])
    report=dict(complete=not problems,total=len(rows),missing=problems,
        counts={label:{s:counts[label,s] for s in SPLITS} for label in expected},
        duplicate_files_within_splits=len(rows)-len({r['sha256'] for r in rows}),
        unique_tts_parents=len({r['parent_id'] for r in rows if r['engine']!='background'}),
        duration_quantiles_s={label:dict(zip(['p50','p95','p99','max'],map(float,np.quantile(
            [r['duration_s'] for r in rows if r['label']==label],[.5,.95,.99,1]))))
            for label in expected if any(r['label']==label for r in rows)},
        note='Synthetic speech test only. Signal checks do not verify pronunciation or real-world accuracy.')
    save_json(root/'quality_report.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    if problems: raise ValueError('Датасет ещё не полон. Продолжите генерацию; manifest сохранён для диагностики.')
    return report

def mix_for_training(root, row, window_seconds=2.5, seed=0, snr_db=15):
    """Example loader: never truncates a command and never mixes across splits."""
    root=Path(root); rng=np.random.default_rng(seed); y=load_audio(root/row['path'])
    n=round(window_seconds*16000)
    if len(y)>n: raise ValueError('Фраза длиннее окна. Увеличьте окно; не обрезайте команду.')
    offset=int(rng.integers(n-len(y)+1)); speech=np.zeros(n,dtype='float32'); speech[offset:offset+len(y)]=y
    sources=[s for s in read_jsonl(root/'sources'/'background_manifest.jsonl')
             if s['split']==row['split'] and s['use_for_mixing']]
    if not sources: return speech
    src=sources[int(rng.integers(len(sources)))]; noise=load_audio(root/src['path'])
    if len(noise)<n: raise ValueError('Выбранный фон короче окна.')
    start=int(rng.integers(len(noise)-n+1)); noise=noise[start:start+n]
    # SNR based on the speech clip, not the padded window.
    rms_s=np.sqrt(np.mean(y.astype('float64')**2)); rms_n=np.sqrt(np.mean(noise.astype('float64')**2))
    mixed=speech+noise*(rms_s/max(rms_n,1e-8))*10**(-snr_db/20)
    return mixed/max(1.,float(np.max(np.abs(mixed)))/.98)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=['plan','silero','xtts','background','finalize','download'])
    parser.add_argument('--root',required=True); parser.add_argument('--config'); parser.add_argument('--bundle')
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    if args.action=='plan': plan(args.root,json.loads(Path(args.config).read_text(encoding='utf-8')))
    elif args.action in ['silero','xtts']: generate_tts(args.root,args.action,args.limit)
    elif args.action=='background': generate_background(args.root,args.bundle)
    elif args.action=='download': download_sources(args.bundle,args.config)
    else:
        finalize(args.root)
        merge_imports(args.root)

exec(Path(__file__).with_name('dataset_extensions.py').read_text(encoding='utf-8'))

if __name__=='__main__': main()
