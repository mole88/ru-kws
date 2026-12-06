"""Offline checks for the Colab dataset builder; no model downloads."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

spec = importlib.util.spec_from_file_location('dataset_worker', Path(__file__).resolve().parents[1]/'scripts/dataset_worker.py')
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


class DatasetGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)/'new'
        self.cfg = dict(seed=20260913, split_seed=20260907, per_command=20,
            unknown_count=20, background_count=0, silero_fraction=.2,
            min_seconds=.35, max_seconds=2.6, clone_references=['reference.wav'])

    def tearDown(self):
        self.tmp.cleanup()

    def speech(self, seconds=1, seed=0):
        return np.random.default_rng(seed).uniform(-.1, .1, round(seconds*16000)).astype('float32')

    def test_trim_and_reject(self):
        y = np.concatenate([np.zeros(16000), self.speech(), np.zeros(16000)])
        cleaned, meta = d.clean_audio(y, 'next', self.cfg)
        self.assertLess(len(cleaned), 1.4*16000)
        self.assertGreater(meta['trimmed_left_s'], .8)
        for y in [self.speech(.1), self.speech(3), np.zeros(16000), np.array([np.nan])]:
            with self.assertRaises(ValueError): d.clean_audio(y, 'unknown', self.cfg)
        self.assertEqual(len(d.clean_audio(np.zeros(48000), 'background', self.cfg)[0]), 48000)

    def test_full_plan_counts_and_clones(self):
        cfg = dict(self.cfg, per_command=5000, unknown_count=10000)
        rows = d.plan(self.root, cfg)
        self.assertEqual(len(rows), 40000)
        for label in d.COMMANDS:
            self.assertEqual(sum(r['label']==label for r in rows), 5000)
        clones = [r for r in rows if r.get('clone_references')]
        self.assertEqual(len(clones), 4480)
        self.assertTrue(all(r['split']=='train' and r['speaker_group']=='human:sergey' for r in clones))
        self.assertEqual(rows, d.plan(self.root, cfg))
        with self.assertRaises(ValueError): d.plan(self.root, dict(cfg, max_seconds=3))

    def test_commit_finalize_merge_and_resume(self):
        legacy = Path(self.tmp.name)/'old'; legacy.mkdir()
        self.cfg['old_dataset'] = str(legacy)
        plans = d.plan(self.root, self.cfg)
        first = plans[0]
        with self.assertRaises(ValueError):
            d.commit_audio(self.root, first, self.speech(3), {})
        self.assertFalse(d.completed(self.root, first))
        for i, row in enumerate(plans):
            d.commit_audio(self.root, row, self.speech(seed=i), {'parent_id':row['id']})
        d.finalize(self.root)
        self.assertTrue(d.completed(self.root, first))
        source = json.loads((self.root/'records'/f"{first['id']}.json").read_text())
        imports = []
        for i, (seconds, split, group) in enumerate([(1,'train','new_speaker'), (3,'train','new_speaker'),
                (1,'val',first['speaker_group'])]):
            path=legacy/f'{i}.wav'; sf.write(path,self.speech(seconds, seed=1000+i),16000,subtype='PCM_16')
            imports.append(dict(id=f'old{i}',path=path.name,label='next',split=split,
                speaker_group=group,sha256=d.hashlib.sha256(path.read_bytes()).hexdigest()))
        # Guarantee conflict with an existing speaker regardless of first split.
        imports[2]['split'] = 'test' if first['split'] != 'test' else 'train'
        duplicate=legacy/'duplicate.wav'; duplicate.write_bytes((self.root/source['path']).read_bytes())
        imports.append(dict(source,id='duplicate',path=duplicate.name))
        d.save_jsonl(legacy/'manifest.jsonl', imports)
        d.merge_imports(self.root)
        merged = d.read_jsonl(self.root/'manifest.jsonl')
        self.assertEqual(len(merged), len(plans)+1)
        self.assertEqual(len(d.read_jsonl(self.root/'import_excluded.jsonl')),3)
        d.finalize(self.root); d.merge_imports(self.root)
        self.assertEqual(d.read_jsonl(self.root/'manifest.jsonl'),merged)
        (self.root/source['path']).write_bytes(b'broken')
        self.assertFalse(d.completed(self.root, first))

    def test_notebook_syntax_and_embedded_worker(self):
        path=Path(__file__).resolve().parents[1]/'notebooks/russian_commands_expanded_colab.ipynb'
        notebook=json.loads(path.read_text(encoding='utf-8'))
        import ast
        for i,c in enumerate(notebook['cells']):
            if c['cell_type']=='code':
                source=''.join(c['source']); compile(source,f'cell_{i}','exec')
                if source.startswith('WORKER ='):
                    tree=ast.parse(source)
                    worker=ast.literal_eval(tree.body[1].value.args[0])
                    compile(worker,'embedded_worker','exec')
                    self.assertNotIn("with_name('dataset_extensions.py')", worker)


if __name__ == '__main__': unittest.main()
