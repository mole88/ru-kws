"""Reduce private evaluation reports to the aggregate facts used in the public notebooks."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

MODELS = ("original", "ce", "kd", "feature", "teacher")
LABELS = ("next", "back", "repeat", "start_timer", "stop_timer", "time_left", "unknown", "background")
NEGATIVE = {"unknown", "background"}


def clip_summary(report):
    """Count application-level actions from the eight-class confusion matrix."""
    group = report["test"]
    labels, matrix = group["class_order"], group["confusion_matrix"]
    if tuple(labels) != LABELS or len(matrix) != len(labels):
        raise ValueError("Unexpected class order or matrix shape")
    missed = wrong = false = correct = 0
    support = []
    for truth, row in zip(labels, matrix, strict=True):
        if len(row) != len(labels) or not all(type(v) is int and v >= 0 for v in row):
            raise ValueError("Invalid confusion matrix")
        support.append(sum(row))
        for guess, count in zip(labels, row, strict=True):
            if truth == guess:
                correct += count
            elif truth not in NEGATIVE:
                if guess in NEGATIVE:
                    missed += count
                else:
                    wrong += count
            elif guess not in NEGATIVE:
                false += count
    total = sum(support)
    if not total or group["count"] != total or abs(correct / total - group["accuracy"]) > 1e-10:
        raise ValueError("Clip counts and archived accuracy disagree")
    return dict(total=total, support=support, missed=missed, wrong=wrong, false=false,
                accuracy=group["accuracy"], macro_f1=group["macro_f1"])


def read(path):
    return json.loads(Path(path).read_bytes())


def extract(archive, stream_dir, multiscale):
    # These are explicit allow-lists: never copy logs, waveforms, per-file rows or paths.
    with ZipFile(archive) as source:
        reports = {key: json.loads(source.read(key + "_test.json")) for key in MODELS}
        paired = list(csv.DictReader(io.StringIO(source.read("paired_actions.csv").decode("utf-8-sig"))))
    multi = read(multiscale)
    reports["multiscale"] = multi
    if len({r["test_sha256"] for r in reports.values()}) != 1:
        raise ValueError("Compared models must use the same test split")
    models = {k: clip_summary(r) for k, r in reports.items()}
    supports = {tuple(v.pop("support")) for v in models.values()}
    if len(supports) != 1:
        raise ValueError("Supports differ across models")
    for k in MODELS:
        r = reports[k]
        models[k]["parameters"] = r["parameters"]
        centers = r["vanya_center"]
        models[k]["speaker_total"] = centers["count"]
        models[k]["speaker_correct"] = round(centers["count"] * centers["accuracy"])
    rows = [r for r in paired if r["change"] == "KD → Feature" and r["split"] == "test"]
    if len(rows) != 1:
        raise ValueError("Missing or repeated paired comparison")
    fixed, introduced = (int(rows[0][k]) for k in ("fixed", "introduced"))
    errors = lambda r: r["missed"] + r["wrong"] + r["false"]
    if errors(models["kd"]) - errors(models["feature"]) != fixed - introduced:
        raise ValueError("Paired changes disagree with marginal action errors")
    streams = {}
    identities = set()
    for k in MODELS[:-1]:
        event = read(stream_dir / ("stream_" + k) / "metrics.json")
        if event["annotation_status"] != "reviewed" or event["provisional"]:
            raise ValueError("Expected reviewed event labels")
        identities.add((event["hashes"]["wav"], event["hashes"]["annotations"]))
        streams[k] = {field: event[field] for field in ("duration_seconds", "windows", "true_events", "tp", "fp", "fn")}
    if len(identities) != 1:
        raise ValueError("Event evaluations differ in audio or annotations")
    parity = read(stream_dir / "feature_stream_parity.json")
    signals = read(stream_dir / "feature_parity.json")["signals"]
    return dict(schema_version=1, split="v004", class_support=dict(zip(LABELS,supports.pop(),strict=True)),
                clip_models=models, paired_kd_to_feature=dict(fixed=fixed, introduced=introduced),
                reviewed_stream=streams, feature_export={
                    **{k: parity[k] for k in ("windows", "top_class_changes", "threshold_changes", "emission_changes")},
                    "outside_logit_tolerance": sorted(k for k in signals if not signals[k]["strict"])})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--feature-archive", type=Path, required=True)
    p.add_argument("--stream-dir", type=Path, required=True)
    p.add_argument("--multiscale-report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = extract(a.feature_archive, a.stream_dir, a.multiscale_report)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
