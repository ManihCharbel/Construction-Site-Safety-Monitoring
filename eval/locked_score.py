"""Check completeness before running the existing scorer on the locked test set."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import yaml

from eval.harness import CONFIG, load_judgements, load_protocol, score, sha256, write_report
from eval.matching import load_alerts
from eval.stages import SystemSpec
from eval.truth import PPE_VIEWS, load

CONFIGS = Path(__file__).resolve().parent / "configs"


def selection(include_shake: bool) -> dict:
    locked = yaml.safe_load((CONFIGS / "test_selection.yaml").read_text(encoding="utf-8"))
    clips = dict(locked["clips"])
    if include_shake:
        extra = yaml.safe_load((CONFIGS / "test_selection_shake.yaml").read_text(encoding="utf-8"))[
            "parts"
        ]
        clips.update({name: {**entry, "shots": entry["pieces"]} for name, entry in extra.items()})
    return clips


def check_inputs(
    truth_dir: Path,
    runs_dir: Path,
    clips: dict,
    systems: dict[str, SystemSpec],
    min_seconds: float,
    frame_period: float,
) -> list[str]:
    problems = []
    sample_times = {}
    for clip, entry in clips.items():
        path = truth_dir / f"{clip}.json"
        try:
            truth = load(path)
            if truth.clip != clip:
                raise ValueError(f"truth identifies a different clip ({truth.clip})")
            if truth.site and truth.site != entry["site"]:
                raise ValueError("truth site differs from the locked selection")
            shots = truth.scored_shots(min_seconds, PPE_VIEWS)
            ids = {shot.id for shot in shots}
            expected = entry["shots"]
            if expected != "all" and ids != set(expected):
                raise ValueError(f"scored shots {sorted(ids)} differ from {sorted(expected)}")
            samples = [sample for sample in truth.samples if sample.shot in ids]
            for sid in sorted(ids - {sample.shot for sample in samples}):
                problems.append(f"{path}: scored shot {sid} has no labelled samples")
            if not shots:
                raise ValueError("no scored shots")
            sample_times[clip] = [sample.t for sample in samples]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            problems.append(f"{path}: {exc}")

    for name, spec in systems.items():
        folder = runs_dir / name
        path = folder / "meta.json"
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            if meta["set"] != "test":
                raise ValueError("metadata must identify a test run")
            if meta["spec"] != asdict(spec) or set(meta["types"]) != set(spec.types()):
                raise ValueError("metadata differs from the frozen system settings")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"{path}: {exc}")
        for clip in clips:
            alerts = folder / f"{clip}.alerts.jsonl"
            decisions = folder / f"{clip}.judgements.jsonl"
            try:
                rows = load_alerts(alerts, name)
                valid_types = set(spec.types())
                if any(
                    a.clip != clip or a.type not in valid_types or not isfinite(a.confirmed)
                    for a in rows
                ):
                    raise ValueError("alert clip, type or timestamp does not match the test run")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                problems.append(f"{alerts}: {exc}")
            try:
                judgements = load_judgements(decisions)
                if not judgements:
                    raise ValueError("missing or empty judgement log")
                times = sorted(judgements)
                if not all(isfinite(t) for t in times):
                    raise ValueError("judgement timestamps must be finite")
                missing = 0
                for t in sample_times.get(clip, ()):
                    i = bisect_left(times, t)
                    nearest = times[max(0, i - 1) : i + 1]
                    missing += not any(abs(t - other) <= frame_period + 1e-9 for other in nearest)
                if missing:
                    problems.append(f"{decisions}: no replay frames near {missing} truth samples")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                problems.append(f"{decisions}: {exc}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--systems", nargs="+", required=True)
    parser.add_argument("--primary", default="S2")
    parser.add_argument("--include-shake", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if not args.check_only and args.out is None:
        parser.error("--out is required when scoring")
    if not args.check_only and args.out.exists():
        parser.error("--out must be a new directory")
    if args.primary not in args.systems:
        parser.error("--primary must appear in --systems")
    frozen_path = CONFIGS / "systems.yaml"
    frozen = yaml.safe_load(frozen_path.read_text(encoding="utf-8"))["systems"]
    unknown = set(args.systems) - frozen.keys()
    if unknown:
        parser.error(f"unknown frozen systems: {sorted(unknown)}")
    systems = {name: SystemSpec(name=name, **frozen[name]) for name in args.systems}
    clips = selection(args.include_shake)
    protocol = load_protocol()
    problems = check_inputs(
        args.truth,
        args.runs,
        clips,
        systems,
        protocol["shots"]["min_scored_seconds"],
        1 / protocol["sampling"]["processed_fps"],
    )
    if problems:
        parser.exit(
            1, "Locked evaluation inputs are incomplete:\n  " + "\n  ".join(problems) + "\n"
        )
    print(f"Checked {len(clips)} clips for {len(systems)} frozen systems.")
    if not args.check_only:
        # The generic scorer scans the whole truth directory before filtering by clip.
        # Stage only the verified filenames so other files cannot shadow a locked label.
        with TemporaryDirectory() as staging:
            truth_dir = Path(staging)
            for clip in clips:
                copyfile(args.truth / f"{clip}.json", truth_dir / f"{clip}.json")
            report = score(
                truth_dir,
                args.runs,
                args.primary,
                list(systems),
                list(clips),
                set_name="locked_plus_shake" if args.include_shake else "locked",
            )
        report["frozen_systems_sha256"] = sha256(frozen_path)
        report["node_config_sha256"] = sha256(CONFIG)
        write_report(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
