from pathlib import Path
worker = Path('/content/ru_dataset_tools.py')
source = worker.read_text(encoding='utf-8')
old = "    todo = [r for r in read_jsonl(root/'generation_plan.jsonl') if r['engine']==engine and not completed(root,r)]"
new = "    print(f'{engine}: reading generation plan and checking saved WAVs before GPU loading', flush=True)\n    candidates = [r for r in read_jsonl(root/'generation_plan.jsonl') if r['engine']==engine]\n    todo = []\n    started = last_log = time.monotonic()\n    print(f'{engine}: checking {len(candidates)} records', flush=True)\n    for index, spec in enumerate(candidates, 1):\n        if not completed(root, spec): todo.append(spec)\n        now = time.monotonic()\n        if index == 1 or index % 100 == 0 or now-last_log >= 10 or index == len(candidates):\n            print(f'{engine}: checked {index}/{len(candidates)}, ready={index-len(todo)}, pending={len(todo)}, elapsed={(now-started)/60:.1f} min', flush=True)\n            last_log = now\n    print(f'{engine}: verification finished; pending={len(todo)}; loading model next', flush=True)"
if old in source:
    worker.write_text(source.replace(old, new), encoding='utf-8')
    print('Resume logging enabled')
else:
    print('Original line not found; worker may already be updated')
