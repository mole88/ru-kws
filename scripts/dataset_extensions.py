"""Cleaning, real recordings and legacy import, embedded into the Colab worker."""

def validate_duration(y, label, cfg):
    if label == 'background':
        return
    lo, hi = cfg.get('min_seconds', .35), cfg.get('max_seconds', 2.60)
    if not lo <= len(y) / 16000 <= hi:
        raise ValueError(f'duration_rejected: {len(y)/16000:.4f}s outside [{lo}, {hi}]')


def clean_audio(y, label, cfg):
    check_audio(y, False)
    original = len(y)
    start, end = 0, original
    if label != 'background':
        frame, hop = 320, 160
        padded = np.pad(y, (0, max(0, frame-len(y))))
        frames = np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop]
        rms = np.sqrt(np.mean(frames.astype('float64')**2, axis=1))
        threshold = max(float(rms.max()) * 10**(-35/20), 10**(-55/20))
        active = np.flatnonzero(rms > threshold)
        if not len(active):
            raise ValueError('no_activity_detected')
        margin = round(cfg.get('margin_ms', 150) * 16)
        start = max(0, int(active[0])*hop-margin)
        end = min(original, int(active[-1])*hop+frame+margin)
        y = y[start:end]
        validate_duration(y, label, cfg)
    return y, dict(original_duration_s=original/16000,
                   trimmed_left_s=start/16000, trimmed_right_s=(original-end)/16000)


def contained(root, relative):
    root = Path(root).resolve()
    path = (root/relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path outside source: {relative}')
    return path


def prepare_recordings(source, dest, cfg):
    """Only accepted takes from the recorder manifest, never orphan WAVs."""
    source, dest = Path(source), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    accepted, rejected = [], []
    seen = set()
    for index, row in enumerate(read_jsonl(source/'manifest.jsonl')):
        try:
            if row.get('accepted') is not True or row.get('error'):
                raise ValueError('not_accepted_by_recorder')
            if row['label'] not in COMMANDS:
                raise ValueError('unexpected_label')
            if row.get('speaker') != 'sergey':
                raise ValueError('unexpected_speaker')
            path = contained(source, row['wav'])
            raw_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if raw_hash in seen:
                raise ValueError('duplicate_source')
            y, trim = clean_audio(load_audio(path), row['label'], cfg)
            ident = 'real_' + raw_hash[:24]
            out = dest/'audio'/f'{ident}.wav'
            out.parent.mkdir(exist_ok=True)
            sf.write(out, y, 16000, subtype='PCM_16')
            accepted.append(dict(id=ident, path=out.relative_to(dest).as_posix(),
                label=row['label'], text=row.get('text'), split='train', engine='real',
                speaker_group='human:sergey', parent_id=ident, sample_kind='human_recording',
                source_wav=row['wav'], source_sha256=raw_hash, duration_s=len(y)/16000,
                sample_rate=16000, sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                qc='edge_trim_and_duration_filter', listening_reviewed=False, **trim))
            seen.add(raw_hash)
        except (ValueError, OSError, KeyError) as exc:
            rejected.append(dict(index=index, wav=row.get('wav'), reason=str(exc)))
    if not accepted:
        raise ValueError('No accepted recordings available for training and cloning')
    # Join short commands into three references, each around 8-12 seconds.
    references, chunks, duration = [], [], 0
    for row in sorted(accepted, key=lambda r: (-r['duration_s'], r['id'])):
        chunks.extend([load_audio(dest/row['path']), np.zeros(1600, dtype='float32')])
        duration += row['duration_s'] + .1
        if duration >= 8:
            ref = dest/f'reference_{len(references)+1}.wav'
            sf.write(ref, np.concatenate(chunks), 16000, subtype='PCM_16')
            references.append(ref.name)
            chunks, duration = [], 0
            if len(references) == 3:
                break
    if not references:
        raise ValueError('Need at least 8 seconds of accepted speech for XTTS references')
    save_jsonl(dest/'manifest.jsonl', accepted)
    save_json(dest/'labels.json', {k:i for i,k in enumerate([*COMMANDS, 'unknown', 'background'])})
    for split in SPLITS:
        save_jsonl(dest/'splits'/f'{split}.jsonl', accepted if split == 'train' else [])
    save_jsonl(dest/'excluded.jsonl', rejected)
    save_json(dest/'references.json', references)
    save_json(dest/'preparation_report.json', dict(accepted=len(accepted), rejected=len(rejected),
        counts=dict(collections.Counter(r['label'] for r in accepted)), references=references))
    return accepted


def merge_imports(root):
    """Append cleaned old/real examples; preserve splits and reject leakage."""
    root = Path(root)
    cfg = json.loads((root/'generation_config.json').read_text(encoding='utf-8'))
    report = json.loads((root/'quality_report.json').read_text(encoding='utf-8'))
    if not report['complete']:
        raise ValueError('Finish generation before merging')
    save_json(root/'quality_report.json', dict(report, complete=False))
    rows = read_jsonl(root/'manifest.jsonl')
    maps = {key: {} for key in ['speaker_group', 'parent_id', 'source_group', 'text_group']}
    hashes = set()
    def register(r):
        hashes.add(r['sha256'])
        for key, groups in maps.items():
            if key == 'text_group' and r['label'] != 'unknown':
                continue
            if r.get(key): groups[r[key]] = r['split']
    for row in rows: register(row)
    excluded, added = [], collections.Counter()
    sources = [('real', cfg.get('real_dataset')), ('legacy', cfg.get('old_dataset'))]
    for kind, source in sources:
        if not source: continue
        source = Path(source)
        source_rows = read_jsonl(source/'manifest.jsonl')
        if source.resolve() == root.resolve(): raise ValueError('Source equals output')
        for row in source_rows:
            try:
                if row['label'] not in [*COMMANDS, 'unknown', 'background']:
                    raise ValueError('unknown_label')
                if row['split'] not in SPLITS: raise ValueError('unknown_split')
                if kind == 'real' and row['split'] != 'train': raise ValueError('real_must_be_train')
                path = contained(source, row['path'])
                if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                    raise ValueError('source_checksum_mismatch')
                y, trim = clean_audio(load_audio(path), row['label'], cfg)
                for key, groups in maps.items():
                    if key == 'text_group' and row['label'] != 'unknown': continue
                    if row.get(key) in groups and groups[row[key]] != row['split']:
                        raise ValueError(f'split_conflict:{key}')
                ident = kind+'_'+stable([row['id'], row['sha256']])[:24]
                dest = root/'audio'/kind/f'{ident}.wav'
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Encode in memory first so rejected duplicates leave no WAVs.
                import io
                buf = io.BytesIO(); sf.write(buf, y, 16000, format='WAV', subtype='PCM_16')
                digest = hashlib.sha256(buf.getvalue()).hexdigest()
                if digest in hashes: raise ValueError('duplicate_audio')
                dest.write_bytes(buf.getvalue())
                updated = dict(row, **{**trim, 'id': ident, 'path': dest.relative_to(root).as_posix(),
                    'duration_s': len(y)/16000, 'sample_rate': 16000, 'sha256': digest,
                    'import_kind': kind, 'original_id': row['id'],
                    'qc': 'edge_trim_and_duration_filter'})
                rows.append(updated); register(updated); added[kind] += 1
            except (ValueError, OSError, KeyError) as exc:
                excluded.append(dict(kind=kind, id=row.get('id'), reason=str(exc)))
        # Keep provenance/cache paths used by the old manifest and training augmentation.
        if kind == 'legacy' and (source/'sources').exists():
            dest = root/'sources'/'legacy'
            shutil.copytree(source/'sources', dest, dirs_exist_ok=True)
            for row in rows:
                if row.get('import_kind') == kind and row.get('parent_path'):
                    row['parent_path'] = 'sources/legacy/' + row['parent_path'].removeprefix('sources/')
    save_jsonl(root/'import_excluded.jsonl', excluded)
    save_jsonl(root/'manifest.jsonl', rows)
    for split in SPLITS:
        save_jsonl(root/'splits'/f'{split}.jsonl', [r for r in rows if r['split']==split])
    report.update(complete=True, generated_total=report['total'], total=len(rows),
        imported=dict(added), import_excluded=len(excluded),
        combined_counts=dict(collections.Counter(r['label'] for r in rows)))
    save_json(root/'quality_report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
