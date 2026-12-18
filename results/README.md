# Evidence: frozen v004

[v004-summary.json](v004-summary.json) contains aggregate counts and metrics only. No audio, clip paths, speaker IDs, per-file predictions, model weights or environment logs are included.

| Source | Published fields |
| --- | --- |
| Final v004 feature experiment, archived `*_test.json` | Common test support; misses, substitutions and false activations computed from the confusion matrices; accuracy and macro-F1; one centered-speaker diagnostic. |
| Same run, `paired_actions.csv` | Corrected and introduced action errors for feature vs. logit KD on the same held-out clips. |
| Matched v004 multi-scale trial, `multiscale_test.json` | Held-out clip results; extraction checks the test-split digest against the other models. |
| Four `stream_*/metrics.json` reports | One shared recording and reviewed annotation set; duration, window count and TP/FP/FN. |
| Feature student's export and streaming parity reports | Decision changes and signals outside logit tolerance. This is not a device benchmark. |

Regenerate from a local copy of the experiment reports:

```bash
python scripts/summarize_defense.py --feature-archive KWS_feature_results.zip --stream-dir feature24 --multiscale-report freeze22/multiscale_test.json --output results/v004-summary.json
```

The [older September baseline](../docs/baseline-results.md) used different splits and draft event annotations. Do not rank it against the reviewed v004 scores.
