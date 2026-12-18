# Notebook guide

## Defense (CPU, no private files)

Open in order, or read the saved outputs directly on GitHub.

| Notebook | Question | What the cells actually run |
| --- | --- | --- |
| [01 · From waveform to command](01_waveform_to_command.ipynb) | What fits in the compact network? | Generated tone → log-mel frontend → single- and multi-scale classifiers. |
| [02 · Held-out results](02_held_out_results.ipynb) | Does feature transfer help? | Recompute action totals, paired changes and plots from archived aggregates. |
| [03 · Streaming events](03_streaming_events.ipynb) | When should the app act? | The real debounce decoder on a synthetic score trace; then the reviewed recording result. |

## Reproduce an experiment (private inputs)

Each notebook previews the exact commands by default. Change the paths and set `EXECUTE = True` only when the required files are available. See the [data contract](../docs/reproduction.md).

1. [Matched multi-scale trial](experiments/01_multiscale.ipynb): train the feature-distillation control and its parameter-matched challenger.
2. [Adapt Whisper Small](experiments/02_whisper_kd.ipynb): train the teacher and run the paired fine-tuning comparison.
3. [Feature transfer](experiments/03_feature_kd.ipynb): compare three students trained from scratch.
4. [Temporal ablations](experiments/04_temporal.ipynb): separate frame alignment, attention and relation transfer. No full-run result is claimed here.

The [baseline training/export workflow](ru_kws_training.ipynb) and [continuous TFLite evaluation](continuous_tflite_evaluation.ipynb) are longer Colab notebooks for supplied data, not the defense walkthrough. Earlier generation, cleanup and overnight notebooks are historical workflows; they are not prerequisites for reading the results. Repeated embedded source and saved Colab logs are excluded from this edition.
