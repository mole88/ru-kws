"""Calibrate per-class EventDecoder thresholds on continuous windows.csv outputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_continuous_tflite import EventDecoder, load_annotations, score_events


def _load_windows(csv_path: Path, names: list[str]) -> tuple[list[tuple[float, np.ndarray]], float]:
    rows = []
    max_t = 0.0
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        prob_cols = [f"p_{name}" for name in names]
        for row in reader:
            t = float(row["end_seconds"])
            max_t = max(max_t, t)
            probs = np.array([float(row[c]) for c in prob_cols], dtype=np.float64)
            rows.append((t, probs))
    if not rows:
        raise ValueError(f"Empty windows CSV: {csv_path}")
    return rows, max_t


def _eval_thresholds(
    pos_windows,
    pos_events,
    pos_duration,
    neg_windows_list,
    names,
    commands,
    ignored,
    thresholds,
    min_consecutive,
    release_seconds,
    cooldown_seconds,
    early_tolerance,
    late_tolerance,
):
    decoder = EventDecoder(names, ignored, 0.5, min_consecutive, release_seconds, cooldown_seconds, thresholds)
    detections = []
    for t, probs in pos_windows:
        ev = decoder.step(t, probs)
        if ev is not None:
            detections.append(ev)
    metrics, _, _ = score_events(pos_events, detections, commands, pos_duration, early_tolerance, late_tolerance)
    neg_fp = 0
    neg_dur = 0.0
    for neg_windows, n_dur in neg_windows_list:
        n_dec = EventDecoder(names, ignored, 0.5, min_consecutive, release_seconds, cooldown_seconds, thresholds)
        for t, probs in neg_windows:
            if n_dec.step(t, probs) is not None:
                neg_fp += 1
        neg_dur += n_dur
    return metrics, neg_fp, neg_dur


def calibrate(
    pos_windows,
    pos_events,
    pos_duration,
    names,
    commands,
    ignored=("unknown", "background"),
    neg_windows_list=(),
    min_consecutive=2,
    release_seconds=0.3,
    cooldown_seconds=1.0,
    early_tolerance=0.0,
    late_tolerance=1.0,
    default_threshold=0.5,
    neg_fp_weight=0.03,
) -> tuple[dict[str, float], dict]:
    thresholds = {c: float(default_threshold) for c in commands}
    candidates = [round(0.30 + 0.05 * i, 2) for i in range(13)]  # 0.30 .. 0.90

    def score_class(cmd: str, th_map: dict[str, float]) -> tuple[float, dict]:
        metrics, neg_fp, neg_dur = _eval_thresholds(
            pos_windows,
            pos_events,
            pos_duration,
            neg_windows_list,
            names,
            commands,
            ignored,
            th_map,
            min_consecutive,
            release_seconds,
            cooldown_seconds,
            early_tolerance,
            late_tolerance,
        )
        cls_m = metrics["per_class"][cmd]
        cls_f1 = cls_m["f1"] or 0.0
        global_f1 = metrics["f1"] or 0.0
        # Prefer higher per-class F1, higher global F1, lower negative false alarms, and closer to 0.5 tie-break
        obj = cls_f1 + 0.5 * global_f1 - neg_fp_weight * neg_fp - 0.001 * abs(th_map[cmd] - default_threshold)
        return obj, {"metrics": metrics, "neg_fp": neg_fp, "neg_dur_s": neg_dur}

    # Coordinate ascent over each command class (2 passes)
    last_info = {}
    for _ in range(2):
        for cmd in commands:
            best_th = thresholds[cmd]
            best_obj = -1e9
            for cand in candidates:
                trial = dict(thresholds)
                trial[cmd] = cand
                obj, info = score_class(cmd, trial)
                if obj > best_obj:
                    best_obj = obj
                    best_th = cand
                    last_info = info
            thresholds[cmd] = best_th

    final_metrics, final_neg_fp, final_neg_dur = _eval_thresholds(
        pos_windows,
        pos_events,
        pos_duration,
        neg_windows_list,
        names,
        commands,
        ignored,
        thresholds,
        min_consecutive,
        release_seconds,
        cooldown_seconds,
        early_tolerance,
        late_tolerance,
    )
    summary = {
        "thresholds": thresholds,
        "positive_metrics": {k: final_metrics[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1", "median_latency_seconds")},
        "negative_fp": final_neg_fp,
        "negative_duration_seconds": final_neg_dur,
        "negative_fp_per_hour": (final_neg_fp * 3600.0 / final_neg_dur) if final_neg_dur > 0 else None,
        "per_class": final_metrics["per_class"],
    }
    return thresholds, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--wav", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output-thresholds", type=Path, required=True)
    p.add_argument("--output-summary", type=Path)
    p.add_argument("--negative-windows", type=Path, nargs="*", default=[])
    p.add_argument("--min-consecutive", type=int, default=2)
    p.add_argument("--release-seconds", type=float, default=0.3)
    p.add_argument("--cooldown-seconds", type=float, default=1.0)
    p.add_argument("--early-tolerance", type=float, default=0.0)
    p.add_argument("--late-tolerance", type=float, default=1.0)
    p.add_argument("--allow-draft", action="store_true")
    p.add_argument("--ignore-labels", nargs="*", default=["unknown", "background"])
    args = p.parse_args(argv)

    import soundfile as sf

    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    names = sorted(labels, key=labels.get)
    commands = [n for n in names if n not in args.ignore_labels]
    info = sf.info(args.wav)
    pos_events, _ = load_annotations(
        args.annotations, args.wav.name, info.samplerate, info.frames, commands, allow_draft=args.allow_draft
    )
    pos_windows, pos_dur = _load_windows(args.windows, names)
    pos_dur = max(pos_dur, info.frames / info.samplerate)
    neg_list = [_load_windows(p, names) for p in args.negative_windows]

    thresholds, summary = calibrate(
        pos_windows,
        pos_events,
        pos_dur,
        names,
        commands,
        ignored=args.ignore_labels,
        neg_windows_list=neg_list,
        min_consecutive=args.min_consecutive,
        release_seconds=args.release_seconds,
        cooldown_seconds=args.cooldown_seconds,
        early_tolerance=args.early_tolerance,
        late_tolerance=args.late_tolerance,
    )
    args.output_thresholds.parent.mkdir(parents=True, exist_ok=True)
    args.output_thresholds.write_text(json.dumps(thresholds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.output_summary:
        args.output_summary.parent.mkdir(parents=True, exist_ok=True)
        args.output_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
