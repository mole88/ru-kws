# Reproduction

## Public walkthrough

Use Python 3.11 or 3.12. Choose matching PyTorch and torchaudio builds for your CPU or GPU. Install `.[notebooks]` as described in the [README](../README.md). To verify all three walkthroughs from the repository root:

```bash
python scripts/run_defense.py
```

Each book runs in a fresh Python kernel. Pass `--write` only when intentionally refreshing the stored outputs. For a self-contained offline copy, run `python scripts/export_walkthrough.py` and open `dist/ru-kws-defense.html` in a browser.

## Full experiments

The private training snapshot, evaluation recordings, adapted teacher and checkpoints are not included. Supply authorized local copies; a clean clone alone **cannot reproduce the model training scores**. Repository results are archived measurements, not outputs of training in the walkthrough.

| Input | Contract |
| --- | --- |
| `datasets/v004/labels.json` | Stable label → integer mapping for six commands, `unknown`, and `background`. All models use this order. |
| `datasets/v004/splits/{train,val,test}.jsonl` | Manifest rows include relative audio paths and the label names in labels.json. The v004 study uses the original row IDs to track hard negatives. Use the same frozen manifests across arms. |
| Audio and augmentations | Readable mono source recordings plus the snapshot's background data and room impulse response manifest. Do not copy evaluation speakers into training. |
| `datasets/v004/evaluation/vanya_test.jsonl` | Historical filename required by the v004 evaluator: 60 recordings of one speaker. These informed earlier design decisions; they are diagnostic only. |
| `weights/small.pt` | Official multilingual Whisper Small checkpoint for distillation. The source checks its digest. |
| Run outputs | The paired trial produces `control_best.pt`; teacher adaptation produces `teacher_best.pt`. Downstream runs verify the source/split identity before training. |

Install the extra dependency for experiments 2–4:

```bash
python -m pip install -e ".[distillation]"
```

1. Train the [matched control and multi-scale model](../notebooks/experiments/01_multiscale.ipynb).
2. [Adapt the teacher](../notebooks/experiments/02_whisper_kd.ipynb) using that control and snapshot.
3. Run the [feature-transfer comparison](../notebooks/experiments/03_feature_kd.ipynb). The [temporal study](../notebooks/experiments/04_temporal.ipynb) is a separate ablation.
4. Save the code revision, manifests, checkpoint and decoder settings alongside each result. Keep the test split out of threshold tuning and checkpoint selection.

For the earlier baseline use [training and FP32 export](../notebooks/ru_kws_training.ipynb); for a supplied waveform model and annotated audio use [event evaluation](../notebooks/continuous_tflite_evaluation.ipynb). Both are optional Colab/Drive workflows. The command-free audio stage measures false triggers per hour; do not infer that rate from a recording scripted to contain commands.

## Developer checks

```bash
python -m pip install -e ".[dev,notebooks,distillation]"
python -m pytest -q
python scripts/run_defense.py
```

The pytest suite includes a one-epoch round trip on synthetic WAV files. Smoke data checks the pipeline; it is not evidence of model quality. Export and phone latency are separate tests.
