#!/usr/bin/env python3
"""Create a deterministic, tune-grouped GuitarSet split audit manifest.

The split is for development only: prior reports have already examined the
GuitarSet corpus, so the prospective holdout is explicitly not a blind test.
No annotations or audio are copied or changed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

NAME = re.compile(r"^(?P<session>\d{2})_(?P<core>.+)_(?P<take>comp|solo)$")
FAMILY = re.compile(r"^(?P<family>BN|Funk|Jazz|Rock|SS)\d+-")
TRAIN_SESSIONS = {"00", "01", "02"}
HOLDOUT_SESSIONS = {"03", "04", "05"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--audio", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    ann_dir = args.annotations.resolve(strict=True)
    audio_dir = args.audio.resolve(strict=True)
    files = sorted(ann_dir.glob("*.jams"))
    if len(files) != 360:
        raise SystemExit(f"expected 360 GuitarSet annotations, found {len(files)}")

    grouped: dict[str, list[tuple[Path, str, str, str, Path]]] = defaultdict(list)
    for ann in files:
        m = NAME.fullmatch(ann.stem)
        if not m:
            raise SystemExit(f"unexpected GuitarSet annotation name: {ann.name}")
        session, core, take = m.group("session", "core", "take")
        audio = audio_dir / f"{ann.stem}_mic.wav"
        if not audio.is_file():
            raise SystemExit(f"missing paired microphone audio: {audio}")
        grouped[core].append((ann, session, take, core, audio))

    families: dict[str, list[str]] = defaultdict(list)
    for core in grouped:
        m = FAMILY.match(core)
        if not m:
            raise SystemExit(f"unrecognized tune-family key: {core}")
        families[m.group("family")].append(core)
    if set(families) != {"BN", "Funk", "Jazz", "Rock", "SS"}:
        raise SystemExit(f"unexpected GuitarSet families: {sorted(families)}")

    core_role: dict[str, str] = {}
    ordering = {}
    for family, cores in sorted(families.items()):
        if len(cores) != 6:
            raise SystemExit(f"expected six tune groups in {family}, found {len(cores)}")
        ranked = sorted(cores, key=lambda c: hashlib.sha256(f"guitarset-grouped-v1:{c}".encode()).hexdigest())
        ordering[family] = ranked
        for i, core in enumerate(ranked):
            core_role[core] = "train_tune" if i < 4 else ("validation_tune" if i == 4 else "holdout_tune")

    rows = []
    roles = Counter()
    for core, items in sorted(grouped.items()):
        sessions = {x[1] for x in items}
        takes = {x[2] for x in items}
        if sessions != TRAIN_SESSIONS | HOLDOUT_SESSIONS or takes != {"comp", "solo"} or len(items) != 12:
            raise SystemExit(f"incomplete repetition group {core}: {len(items)} entries, sessions={sessions}, takes={takes}")
        for ann, session, take, _, audio in items:
            tune_role = core_role[core]
            if tune_role == "train_tune" and session in TRAIN_SESSIONS:
                role = "train"
            elif tune_role == "validation_tune" and session in TRAIN_SESSIONS:
                role = "validation"
            elif tune_role == "holdout_tune" and session in HOLDOUT_SESSIONS:
                role = "prospective_crossed_holdout_not_blind"
            else:
                role = "unused_cross_combination"
            roles[role] += 1
            rows.append({
                "session": session,
                "tune_group": core,
                "family": FAMILY.match(core).group("family"),
                "take": take,
                "tune_role": tune_role,
                "role": role,
                "annotation": ann.name,
                "annotation_sha256": sha256(ann),
                "audio": audio.name,
                "audio_sha256": sha256(audio),
            })

    if roles != Counter({
        "train": 120,
        "validation": 30,
        "prospective_crossed_holdout_not_blind": 30,
        "unused_cross_combination": 180,
    }):
        raise SystemExit(f"unexpected role counts: {roles}")
    by_role_groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["role"] in {"train", "validation", "prospective_crossed_holdout_not_blind"}:
            by_role_groups[row["tune_role"]].add(row["tune_group"])
    if not (by_role_groups["train_tune"].isdisjoint(by_role_groups["validation_tune"])
            and by_role_groups["train_tune"].isdisjoint(by_role_groups["holdout_tune"])
            and by_role_groups["validation_tune"].isdisjoint(by_role_groups["holdout_tune"])):
        raise SystemExit("tune-group leakage between roles")

    out = {
        "schema": "mtab.guitarset-group-split.v1",
        "warning": "Development split only, not a blind benchmark. GuitarSet and its annotations have been used in prior experiments; the prospective crossed holdout must not be described as untouched independent test data.",
        "source": "GuitarSet 1.1.0; audio and JAMS files referenced by basename and SHA-256 only; no source files copied or altered.",
        "grouping": "A tune group is the filename core after removing the two-digit player/session prefix and _comp/_solo suffix. Tune groups are assigned whole within each family; sessions 00-02 are the development-player side and 03-05 the historical held-out-player side.",
        "assignment_seed": "guitarset-grouped-v1",
        "family_tune_order": ordering,
        "counts": dict(sorted(roles.items())),
        "entries": sorted(rows, key=lambda r: (r["role"], r["session"], r["tune_group"], r["take"])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "annotations": len(rows), "roles": dict(roles)}, indent=2))


if __name__ == "__main__":
    main()
