#!/usr/bin/env python3
"""Audio/context string-choice probe on the grouped GuitarSet development split.

This is an ORACLE-NOTE conditional fingering diagnostic: reference pitch,
onset, and duration are supplied; only the annotated string is hidden from the
features. It does not measure end-to-end guitar transcription. The crossed
holdout is deliberately not read by this tool.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft
from sklearn.ensemble import HistGradientBoostingClassifier

TOOLS = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(TOOLS))
from contextual_string_probe import feature_rows, read_events  # noqa: E402

SR = 16000
NFFT = 2048
HOP = 256
OPEN = np.array([40, 45, 50, 55, 59, 64], dtype=np.int16)
MODEL = dict(max_iter=350, learning_rate=0.05, max_leaf_nodes=31,
             l2_regularization=1.0, random_state=0)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or rate not in (44100, 16000):
        raise ValueError(f"{path}: expected mono/stereo 44.1 kHz or 16 kHz WAV, got {audio.shape} at {rate}")
    if rate != SR:
        g = math.gcd(rate, SR)
        audio = resample_poly(audio, SR // g, rate // g).astype(np.float32)
    times, _, z = stft(audio, fs=SR, nperseg=NFFT, noverlap=NFFT-HOP,
                       boundary="zeros", padded=True)
    return times, np.abs(z).astype(np.float32)


def audio_rows(events, path: Path) -> np.ndarray:
    times, mag = spectrum(path)
    df = SR / NFFT
    output = []
    for start, _end, midi, _string in events:
        center = max(0.0, float(start))
        f0 = 440.0 * 2 ** ((int(midi) - 69) / 12)
        row = []
        for lo, hi in ((0.00, 0.10), (0.06, 0.20), (0.15, 0.35)):
            idx = np.flatnonzero((times >= center + lo) & (times <= center + hi))
            if not len(idx):
                idx = np.array([int(np.argmin(np.abs(times-center-0.08)))])
            mean = mag[:, idx].mean(axis=1)
            total = float(np.linalg.norm(mean) + 1e-9)
            harmonics = []
            for k in range(1, 9):
                freq = f0 * k
                if freq >= SR / 2:
                    harmonics.append(0.0)
                else:
                    b = int(round(freq / df))
                    harmonics.append(float(np.max(mean[max(0,b-1):min(len(mean),b+2)])))
            h = np.asarray(harmonics, dtype=np.float64)
            norm = float(h.sum() + 1e-9)
            row.extend([float(np.log1p(total)), float(h[0]/norm),
                        float(np.max(h)/norm), float(h[:4].sum()/norm),
                        float(h[4:].sum()/norm), float(np.argmax(h)+1)])
            row.extend((h/norm).tolist())
            weights = mean / (mean.sum() + 1e-9)
            centroid = float(np.sum(weights*np.arange(len(mean))*df))
            entropy = float(-np.sum(weights*np.log(weights+1e-12)))
            row.extend([centroid, entropy])
        output.append(row)
    return np.asarray(output, dtype=np.float32)


def load_partition(manifest, role, annotations: Path, audio: Path):
    xs_context, xs_audio, ys, records = [], [], [], []
    for item in manifest["entries"]:
        if item["role"] != role:
            continue
        ann = annotations / item["annotation"]
        wav = audio / item["audio"]
        if sha256(ann) != item["annotation_sha256"] or sha256(wav) != item["audio_sha256"]:
            raise ValueError(f"input hash mismatch: {ann.name} / {wav.name}")
        events = read_events(ann)
        context, labels = feature_rows(events)
        timbre = audio_rows(events, wav)
        if len(context) != len(labels) or len(labels) != len(timbre):
            raise ValueError(f"feature/reference row mismatch in {ann.name}")
        pitches = np.asarray([e[2] for e in events], dtype=np.int16)
        strings = np.asarray(labels, dtype=np.int8)
        legal = (pitches >= OPEN[strings]) & (pitches <= OPEN[strings] + 22)
        xs_context.append(np.asarray(context, dtype=np.float32))
        xs_audio.append(timbre)
        ys.append(strings)
        records.append({"annotation": ann.name, "audio": wav.name,
                        "session": item["session"], "tune_group": item["tune_group"],
                        "take": item["take"], "notes": len(events),
                        "playable_reference_notes": int(legal.sum()),
                        "unplayable_reference_notes": int((~legal).sum()),
                        "context": np.asarray(context, dtype=np.float32),
                        "audio_features": timbre, "labels": strings,
                        "pitches": pitches, "legal": legal, "events": events})
    if not records:
        raise ValueError(f"no rows for split role {role}")
    return (np.concatenate(xs_context), np.concatenate(xs_audio), np.concatenate(ys), records)


def probabilities(model, x):
    prob = np.zeros((len(x), 6), dtype=np.float64)
    raw = model.predict_proba(x)
    for j, cls in enumerate(model.classes_.astype(int)):
        prob[:, cls] = raw[:, j]
    return prob


def prediction(model, x, pitch):
    prob = probabilities(model, x)
    legal = (pitch[:, None] >= OPEN[None, :]) & (pitch[:, None] <= OPEN[None, :] + 22)
    pred = np.argmax(np.where(legal, prob, -1.0), axis=1)
    return pred


def score(y, pred, legal, records):
    correct = (y == pred) & legal
    n = int(legal.sum())
    macro = []
    per_record = []
    i = 0
    for row in records:
        count = int(row["playable_reference_notes"])
        c = int(correct[i:i+len(row["labels"])].sum())
        if count:
            macro.append(c/count)
        per_record.append({"annotation": row["annotation"],
                           "playable_notes": count,
                           "correct_strings": c,
                           "accuracy": c/count if count else None})
        i += len(row["labels"])
    return {"correct_strings": int(correct.sum()), "playable_reference_notes": n,
            "unplayable_reference_notes": int((~legal).sum()),
            "micro_exact_string_accuracy": float(correct.sum()/n) if n else None,
            "macro_recording_exact_string_accuracy": float(np.mean(macro)) if macro else None,
            "per_recording": per_record}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--costs-out", type=Path,
                     help="optional directory for per-reference note costs to compare through the production beam")
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("schema") != "mtab.guitarset-group-split.v1":
        raise ValueError("unexpected split manifest schema")
    train = load_partition(manifest, "train", args.annotations, args.audio)
    valid = load_partition(manifest, "validation", args.annotations, args.audio)
    xctx_tr, xaud_tr, ytr, train_records = train
    xctx_va, xaud_va, yva, val_records = valid
    if set(np.unique(ytr)) != set(np.unique(yva)):
        raise ValueError("training/validation string classes differ")
    combined = np.concatenate([xctx_tr, xaud_tr], axis=1)
    combined_va = np.concatenate([xctx_va, xaud_va], axis=1)
    models = {
        "lowest_fret_baseline": None,
        "context_only": HistGradientBoostingClassifier(**MODEL),
        "audio_only": HistGradientBoostingClassifier(**MODEL),
        "audio_plus_context": HistGradientBoostingClassifier(**MODEL),
    }
    models["context_only"].fit(xctx_tr, ytr)
    models["audio_only"].fit(xaud_tr, ytr)
    models["audio_plus_context"].fit(combined, ytr)
    y = np.concatenate([r["labels"] for r in val_records])
    pitches = np.concatenate([r["pitches"] for r in val_records])
    legal = np.concatenate([r["legal"] for r in val_records])
    baseline = np.asarray([min((s for s in range(6) if 0 <= int(p)-int(OPEN[s]) <= 22),
                               key=lambda s: int(p)-int(OPEN[s]))
                           if np.any((p >= OPEN) & (p <= OPEN+22)) else 0
                           for p in pitches], dtype=np.int8)
    results = {"lowest_fret_baseline": score(y, baseline, legal, val_records)}
    for name, model in models.items():
        if model is None:
            continue
        x = xctx_va if name == "context_only" else (xaud_va if name == "audio_only" else combined_va)
        pred = prediction(model, x, pitches)
        results[name] = score(y, pred, legal, val_records)
    if args.costs_out is not None:
        for name in ("context_only", "audio_plus_context"):
            model = models[name]
            x = xctx_va if name == "context_only" else combined_va
            prob = probabilities(model, x)
            directory = args.costs_out / name
            directory.mkdir(parents=True, exist_ok=True)
            cursor = 0
            for record in val_records:
                rows = []
                for start, end, midi, string in record["events"]:
                    row_prob = prob[cursor]
                    legal_strings = (midi >= OPEN) & (midi <= OPEN + 22)
                    costs = np.full(6, 1000.0, dtype=np.float64)
                    costs[legal_strings] = -np.log(np.maximum(row_prob[legal_strings], 1e-9))
                    costs[legal_strings] -= float(costs[legal_strings].min())
                    rows.append({"start": start, "end": end, "midi": midi,
                                 "reference_string": string,
                                 "costs": costs.tolist()})
                    cursor += 1
                output = {"model": name, "notes": rows}
                (directory / f"{Path(record['annotation']).stem}.json").write_text(
                    json.dumps(output, separators=(",", ":")) + "\n")
            if cursor != len(prob):
                raise ValueError(f"cost export row mismatch for {name}: {cursor} vs {len(prob)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "title": "GuitarSet grouped-development oracle-note fingering probe",
        "warning": "Conditional/oracle-note only: validation reference MIDI/onsets/durations are supplied. Tune groups are disjoint, but GuitarSet was used in prior work; this is not blind independent test performance. Do not use sessions 03-05 holdout rows for fitting or threshold choice.",
        "split_manifest": str(args.manifest),
        "split_manifest_sha256": sha256(args.manifest),
        "training_recordings": len(train_records),
        "training_reference_notes": int(len(ytr)),
        "validation_recordings": len(val_records),
        "validation_reference_notes": int(len(yva)),
        "tuning": "standard EADGBE; string index is GuitarSet note_midi data_source 0-5; fret legality 0-22",
        "features": {"context": int(xctx_tr.shape[1]), "audio": int(xaud_tr.shape[1]),
                     "audio_description": "three onset-relative spectral windows; harmonic ratios, brightness, entropy"},
        "classifier": MODEL,
        "results": results,
    }
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: {"micro": v["micro_exact_string_accuracy"],
                          "macro": v["macro_recording_exact_string_accuracy"],
                          "correct": v["correct_strings"], "n": v["playable_reference_notes"]}
                      for k, v in results.items()}, indent=2))
    print(f"wrote {args.out}")

if __name__ == "__main__":
    main()
