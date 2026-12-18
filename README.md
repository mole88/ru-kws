# Russian keyword spotting

A compact detector for six Russian kitchen commands: **next, back, repeat, start timer, stop timer, time left**. Other speech and background sound are separate classes; neither triggers an action.

**[Start the defense walkthrough →](notebooks/01_waveform_to_command.ipynb)**

[Held-out results](notebooks/02_held_out_results.ipynb) · [Streaming events](notebooks/03_streaming_events.ipynb) · [All notebooks](notebooks/README.md)

## Result

| Student training | Missed commands | Wrong commands | False activations | Total action errors |
| --- | ---: | ---: | ---: | ---: |
| Labels only | 3 | 0 | 22 | 25 |
| Labels + teacher logits | 1 | 0 | 23 | 24 |
| Labels + logits + features | 5 | 0 | 15 | 20 |

The three students have **320,040 parameters** each and were scored on the same **4,506 held-out clips**. Feature transfer reduced false activations but increased misses relative to logit-only training. It corrected 13 decisions and introduced 9; one seed does not establish a general advantage. On a separate diagnostic from one known speaker, both reached 44/60 centered commands.

## Run the walkthrough

Use Python 3.11 or 3.12 in a virtual environment. From a clone of this repository:

```bash
python -m pip install -e ".[notebooks]"
python -m jupyterlab notebooks
```

Open `01_waveform_to_command.ipynb` and choose **Run All**. The first three notebooks work on CPU with generated signals and small checked-in aggregate tables. No models or recordings are downloaded. The saved figures on GitHub are outputs from the same cells.

## Source

| Path | Purpose |
| --- | --- |
| [src/ru_kws](src/ru_kws) | Audio frontend, BC-ResNet classifiers, training and TFLite export. |
| [scripts](scripts) | Paired experiments, distillation, threshold calibration and evaluation. |
| [notebooks/experiments](notebooks/experiments) | Four source-backed training recipes. Commands are previews until explicitly enabled. |
| [results](results) | Frozen v004 aggregate metrics, provenance and regeneration command. |
| [voice_recorder](voice_recorder) | Recording utility. Personal recordings are not part of this repository. |

[Training inputs and reproducibility](docs/reproduction.md) · [Historical baseline](docs/baseline-results.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
