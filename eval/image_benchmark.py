"""Image benchmark of the PPE systems on a public PPE dataset.

The dataset is "Dataset of Personal Protective Equipment (PPE)" (Mendeley Data, DOI
10.17632/zkzghjvpn2.7, CC BY 4.0): hand-drawn helmet and vest boxes in four classes (`Helmet`,
`NoHelmet`, `Vest`, `NoVest`). The download holds 200 author photos and the labels of 2,286
images; the 1,646 GDUT-HWD images it also labels come from that dataset and are resized to
640 x 640 by `prepare`.

Systems (settings are the ones fixed on the video tests; nothing is tuned on these images):

- S2: detector at 800 px, size gate 40 px, CHD on the crops, a missing vest read as not wearing.
- S: detector at 640 px, size gate 80 px, CHD on the crops.
- B1: S's workers, colour rule on the head and torso strips.
- B3: S's workers, zero-shot YOLOE-26n on the crops.
- B4: zero-shot YOLOE-26s on the whole image, workers are its own person boxes.
- TinyCLIP: S's workers, a zero-shot image-text match on the head and torso crops.

Each image is judged on its own, with no vote. A system finds workers; the labels whose centre
lies inside a worker's box give that worker's truth for the helmet and the vest. A false alarm is
a worker called "not wearing" on an item the labels say is worn; a violation is caught when the
system says "not wearing" on an item the labels say is missing. "Can't tell" counts as wearing.

    python -m eval.image_benchmark prepare --dataset <unzipped download> --gdut-zip GDUT-HWD.zip \
        --out data/image_benchmark/gdut
    python -m eval.image_benchmark run --dataset <unzipped download> \
        --gdut data/image_benchmark/gdut --out data/image_benchmark/raw.pkl
    python -m eval.image_benchmark score --raw data/image_benchmark/raw.pkl
    python -m eval.image_benchmark compare --raw data/image_benchmark/raw.pkl
    python -m eval.image_benchmark misses --raw data/image_benchmark/raw.pkl
    python -m eval.image_benchmark ablation --raw data/image_benchmark/raw.pkl
    python -m eval.image_benchmark time --dataset <unzipped download> \
        --gdut data/image_benchmark/gdut

`run` without `--gdut` runs only the 200 author photos, which ship in the download.
`run` needs the detector exports in `weights/detector/export/` and the PPE exports in
`data/system_eval/models/`; TinyCLIP needs `transformers` and PyTorch (laptop only).
"""

from __future__ import annotations

import argparse
import copy
import csv
import pickle
import random
import statistics
import time
import zipfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from edge_camera.config import load_config
from edge_camera.ppe import PPEBox, decide
from edge_camera.schema import Box, Detection, PPEState
from eval.stats import bootstrap_p, holm, mcnemar_exact, wilson

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "default.yaml"
DETECTORS = ROOT / "weights" / "detector" / "export"
PPE_MODELS = ROOT / "data" / "system_eval" / "models"
TINYCLIP = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
AUTHOR_DIR = "Author-Collected (Taiwan)"

W, NW, CT = PPEState.WEARING, PPEState.NOT_WEARING, PPEState.CANT_TELL

# Label classes in the dataset's data.yaml order: item and whether it is worn.
CLASSES = {0: ("helmet", "wear"), 1: ("helmet", "no"), 2: ("vest", "no"), 3: ("vest", "wear")}

PHRASES = {
    "helmet": [
        "a photo of the head of a worker wearing a hard hat",
        "a photo of the bare head of a person without a helmet",
    ],
    "vest": [
        "a photo of the torso of a worker wearing a high-visibility safety vest",
        "a photo of the torso of a person in ordinary clothes with no vest",
    ],
}

# Colour-rule baseline (B1), HSV in OpenCV units (H 0-180). Fixed before any run.
HAT_COLOURS = {
    "white": ((0, 0, 185), (180, 45, 255)),
    "yellow": ((18, 100, 120), (35, 255, 255)),
    "orange": ((5, 120, 120), (18, 255, 255)),
    "red_low": ((0, 120, 100), (5, 255, 255)),
    "red_high": ((170, 120, 100), (180, 255, 255)),
    "blue": ((100, 120, 80), (125, 255, 255)),
    "green": ((40, 100, 80), (85, 255, 255)),
}
VEST_COLOURS = {
    "fluo_yellow_green": ((25, 120, 150), (45, 255, 255)),
    "fluo_orange": ((5, 150, 150), (18, 255, 255)),
}
COLOUR_LO, COLOUR_HI = 0.02, 0.35


# ----------------------------------------------------------------------------------------------
# Rows saved by `run`


def det_rows(dets: list[Detection]) -> list:
    return [[d.label, *d.box.as_list(), d.confidence] for d in dets]


def dets_of(rows: list) -> list[Detection]:
    return [Detection(0, r[0], Box(*r[1:5]), r[5]) for r in rows]


def ppe_rows(boxes: list[PPEBox]) -> list:
    return [[b.item, *b.box.as_list(), b.confidence] for b in boxes]


def ppe_boxes(rows: list) -> list[PPEBox]:
    return [PPEBox(r[0], Box(*r[1:5]), r[5]) for r in rows]


# ----------------------------------------------------------------------------------------------
# The colour rule


def colour_share(hsv: np.ndarray, ranges: dict) -> float:
    if hsv.size == 0:
        return 0.0
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges.values():
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return float(np.count_nonzero(mask)) / mask.size


def colour_features(frame: np.ndarray, box: Box, ppe_cfg: dict) -> tuple[float, float]:
    """Share of hard-hat colours in the head band and of vest colours in the torso band of the
    worker's own box."""
    h = box.height
    x1, x2 = int(box.x1), int(np.ceil(box.x2))
    head = frame[int(box.y1) : int(box.y1 + ppe_cfg["head_region_fraction"] * h), x1:x2]
    t0, t1 = ppe_cfg["torso_region"]
    torso = frame[int(box.y1 + t0 * h) : int(box.y1 + t1 * h), x1:x2]
    hat = colour_share(cv2.cvtColor(head, cv2.COLOR_BGR2HSV), HAT_COLOURS) if head.size else 0.0
    vest = colour_share(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV), VEST_COLOURS) if torso.size else 0.0
    return hat, vest


def colour_state(share: float, lo: float = COLOUR_LO, hi: float = COLOUR_HI) -> PPEState:
    if share >= hi:
        return W
    if share <= lo:
        return NW
    return CT


# ----------------------------------------------------------------------------------------------
# Labels and truth


def read_labels(path: Path, size: int = 640) -> list[list[float]]:
    """YOLO label file to [class, x1, y1, x2, y2] in pixels."""
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
            rows.append(
                [
                    c,
                    (cx - w / 2) * size,
                    (cy - h / 2) * size,
                    (cx + w / 2) * size,
                    (cy + h / 2) * size,
                ]
            )
    return rows


def truth_of(box: Box, labels: list[list[float]]) -> dict[str, str | None]:
    """Truth of one worker for each item: 'wear', 'no', or None when the labels inside the box give
    none or contradict each other."""
    got = {"helmet": Counter(), "vest": Counter()}
    for c, x1, y1, x2, y2 in labels:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if box.x1 <= cx <= box.x2 and box.y1 <= cy <= box.y2:
            item, state = CLASSES[c]
            got[item][state] += 1
    out: dict[str, str | None] = {}
    for item, n in got.items():
        out[item] = None if n["wear"] == n["no"] else ("wear" if n["wear"] > n["no"] else "no")
    return out


# ----------------------------------------------------------------------------------------------
# What each system says about each worker: a list of (worker box, helmet state, vest state)

Worker = tuple[Box, PPEState, PPEState]


def ppe_cfg(base: dict, conf: float, missing_vest_not_wearing: bool) -> dict:
    cfg = copy.deepcopy(base)
    cfg["min_box_confidence"] = conf
    cfg["missing_vest_means_not_wearing"] = missing_vest_not_wearing
    return cfg


def crop_workers(rec: dict, key: str, cfg: dict) -> list[Worker]:
    """Workers the detector found and the quality gate passed, judged by a PPE model's boxes on
    their crops with the node's own rule."""
    dets = dets_of(rec["det"])
    out = []
    for k, i in enumerate(rec["passed"]):
        box = dets[i].box
        region = Box(*rec["regions"][k])
        worker = Box(box.x1 - region.x1, box.y1 - region.y1, box.x2 - region.x1, box.y2 - region.y1)
        out.append((box, *decide(ppe_boxes(rec[key][k]), worker, cfg)))
    return out


def colour_workers(rec: dict) -> list[Worker]:
    dets = dets_of(rec["det"])
    return [
        (dets[i].box, colour_state(rec["colour"][k][0]), colour_state(rec["colour"][k][1]))
        for k, i in enumerate(rec["passed"])
    ]


def full_frame_workers(rec: dict, key: str, cfg: dict) -> list[Worker]:
    """Workers are the model's own person boxes on the whole image."""
    boxes = ppe_boxes(rec[key])
    return [
        (b.box, *decide(boxes, b.box, cfg))
        for b in boxes
        if b.item == "person" and b.confidence >= cfg["min_box_confidence"]
    ]


def clip_workers(rec: dict, text: dict) -> list[Worker]:
    """Zero-shot image-text match: a crop is 'not wearing' when it is closer to the phrase for the
    missing item than to the phrase for the worn item."""
    clip = rec.get("clip")
    if clip is None:
        return []
    dets = dets_of(rec["det"])
    out = []
    for k, i in enumerate(rec["passed"]):
        head, torso = clip["head"][k], clip["torso"][k]
        helmet = 100 * (head @ text["helmet"][0] - head @ text["helmet"][1])
        vest = 100 * (torso @ text["vest"][0] - torso @ text["vest"][1])
        out.append((dets[i].box, NW if helmet < 0 else W, NW if vest < 0 else W))
    return out


def systems(base_ppe: dict, text: dict) -> dict[str, Callable[[dict], list[Worker]]]:
    """Each system as a function of one image's raw record."""
    chd25 = ppe_cfg(base_ppe, 0.25, False)
    chd25_missing = ppe_cfg(base_ppe, 0.25, True)
    zs_n = ppe_cfg(base_ppe, 0.1, True)
    zs_s = ppe_cfg(base_ppe, 0.15, True)
    return {
        "S2": lambda r: crop_workers(r["s2"], "chd", chd25_missing),
        "S": lambda r: crop_workers(r["s"], "chd", chd25),
        "TinyCLIP zero-shot": lambda r: clip_workers({**r["s"], "clip": r.get("clip")}, text),
        "B1 colour rule": lambda r: colour_workers(r["s"]),
        "B3 YOLOE-26n on crops": lambda r: crop_workers(r["s"], "zs_n", zs_n),
        "B4 YOLOE-26s whole frame": lambda r: full_frame_workers(r, "ff_zs_s", zs_s),
    }


@dataclass
class Score:
    wearing: int = 0
    false_alarms: int = 0
    not_wearing: int = 0
    caught: int = 0

    @property
    def missed(self) -> int:
        return self.not_wearing - self.caught


def score_system(
    images: dict[str, dict], workers_of: Callable[[dict], list[Worker]], source: str | None = None
) -> Score:
    s = Score()
    for rec in images.values():
        if source and not rec["source"].startswith(source):
            continue
        for box, helmet, vest in workers_of(rec):
            truth = truth_of(box, rec["labels"])
            for item, state in (("helmet", helmet), ("vest", vest)):
                if truth[item] == "wear":
                    s.wearing += 1
                    s.false_alarms += state is NW
                elif truth[item] == "no":
                    s.not_wearing += 1
                    s.caught += state is NW
    return s


def interval(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{100 * k / max(n, 1):.1f}% ({100 * lo:.1f} to {100 * hi:.1f})"


def results_table(raw: dict, source: str | None = None) -> str:
    rows = [
        "| System | Items wearing | False alarms (Wilson 95%) | Items not wearing "
        "| Caught (Wilson 95%) | Missed |",
        "|---|---|---|---|---|---|",
    ]
    base_ppe = load_config(CONFIG)["ppe"]
    for name, fn in systems(base_ppe, raw["text"]).items():
        s = score_system(raw["images"], fn, source)
        rows.append(
            f"| {name} | {s.wearing:,} | {s.false_alarms} = {interval(s.false_alarms, s.wearing)} "
            f"| {s.not_wearing:,} | {s.caught:,} = {interval(s.caught, s.not_wearing)} "
            f"| {s.missed} |"
        )
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------
# Paired comparison of a system with each baseline

# Systems that judge S's worker boxes, so their answers pair item by item.
SAME_WORKERS = {"S", "TinyCLIP zero-shot", "B1 colour rule", "B3 YOLOE-26n on crops"}
BASELINES = [
    "B1 colour rule",
    "B3 YOLOE-26n on crops",
    "B4 YOLOE-26s whole frame",
    "TinyCLIP zero-shot",
]


def item_calls(images: dict[str, dict], workers_of: Callable[[dict], list[Worker]]) -> dict:
    """(image, worker box, item) -> (truth, called not wearing), for every item with a truth."""
    out = {}
    for name, rec in images.items():
        for box, helmet, vest in workers_of(rec):
            truth = truth_of(box, rec["labels"])
            for item, state in (("helmet", helmet), ("vest", vest)):
                if truth[item]:
                    out[(name, *box.as_list(), item)] = (truth[item], state is NW)
    return out


def mcnemar_items(a: dict, b: dict, truth: str) -> float:
    """Exact McNemar test on the items both systems judged with the given truth."""
    keys = [k for k in a.keys() & b.keys() if a[k][0] == truth]
    only_a = sum(a[k][1] and not b[k][1] for k in keys)
    only_b = sum(b[k][1] and not a[k][1] for k in keys)
    return mcnemar_exact(only_a, only_b)


def image_counts(images: dict[str, dict], workers_of: Callable[[dict], list[Worker]]) -> np.ndarray:
    """Per image, in a fixed order: caught, items not wearing, false alarms, items wearing."""
    rows = []
    for name in sorted(images):
        s = score_system({name: images[name]}, workers_of)
        rows.append((s.caught, s.not_wearing, s.false_alarms, s.wearing))
    return np.array(rows, dtype=float).reshape(-1, 4)


def bootstrap_rates(
    a: np.ndarray, b: np.ndarray, resamples: int = 10000, seed: int = 0, chunk: int = 1000
) -> tuple[np.ndarray, np.ndarray]:
    """Resampled differences a - b of the catch rate and of the false alarm rate, with the
    images drawn with replacement and the same draw for both systems."""
    rng = np.random.default_rng(seed)
    n = len(a)
    caught, alarms = [], []
    for start in range(0, resamples, chunk):
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(chunk, resamples - start))
        sa, sb = w @ a, w @ b
        with np.errstate(divide="ignore", invalid="ignore"):
            caught.append(sa[:, 0] / sa[:, 1] - sb[:, 0] / sb[:, 1])
            alarms.append(sa[:, 2] / sa[:, 3] - sb[:, 2] / sb[:, 3])
    return np.concatenate(caught), np.concatenate(alarms)


def difference(values: np.ndarray, observed: float) -> str:
    values = values[~np.isnan(values)]
    if not values.size:
        return "n/a"
    lo, hi = np.percentile(values, [2.5, 97.5])
    return f"{100 * observed:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"


def compare_table(raw: dict, primaries: tuple[str, ...] = ("S2", "S")) -> str:
    """Each primary against each baseline: the difference in catch rate and in false alarm rate
    (points, 95% bootstrap interval over images), with Holm-corrected p across the baselines.
    The p-value is McNemar's exact test when both judge the same workers, else the bootstrap's."""
    images = raw["images"]
    fns = systems(load_config(CONFIG)["ppe"], raw["text"])
    counts = {name: image_counts(images, fns[name]) for name in (*primaries, *BASELINES)}
    calls = {name: item_calls(images, fns[name]) for name in SAME_WORKERS}
    rows = [
        "| System | Baseline | Caught, difference in points (95%) | Holm p "
        "| False alarms, difference in points (95%) | Holm p | Test |",
        "|---|---|---|---|---|---|---|",
    ]
    for primary in primaries:
        found = []
        for base in BASELINES:
            a, b = counts[primary], counts[base]
            boot_c, boot_f = bootstrap_rates(a, b)
            ta, tb = a.sum(0), b.sum(0)
            with np.errstate(divide="ignore", invalid="ignore"):
                obs_c = ta[0] / ta[1] - tb[0] / tb[1]
                obs_f = ta[2] / ta[3] - tb[2] / tb[3]
            if primary in SAME_WORKERS and base in SAME_WORKERS:
                p_c = mcnemar_items(calls[primary], calls[base], "no")
                p_f = mcnemar_items(calls[primary], calls[base], "wear")
                test = "McNemar"
            else:
                p_c = bootstrap_p(boot_c[~np.isnan(boot_c)].tolist())
                p_f = bootstrap_p(boot_f[~np.isnan(boot_f)].tolist())
                test = "bootstrap"
            found.append(
                (base, difference(boot_c, obs_c), p_c, difference(boot_f, obs_f), p_f, test)
            )
        adj_c = holm([f[2] for f in found])
        adj_f = holm([f[4] for f in found])
        for (base, dc, _, df, _, test), pc, pf in zip(found, adj_c, adj_f, strict=True):
            rows.append(
                f"| {primary} | {base} | {dc} | {pvalue(pc)} | {df} | {pvalue(pf)} | {test} |"
            )
    return "\n".join(rows)


def pvalue(p: float) -> str:
    if np.isnan(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ----------------------------------------------------------------------------------------------
# Where a cascade's misses come from

NOT_DETECTED = "worker not detected"
FAILED_GATE = "worker failed the quality gate"
BELOW_CONFIDENCE = "missing-item box below the rule's confidence"
NO_BOX = "no missing-item box"
WEAK_BLOCK = "weak worn-item box blocked the alarm"
READ_AS_WORN = "item read as worn"
BOTH = "worn and missing boxes both: can't tell"
CAUSES = [NOT_DETECTED, FAILED_GATE, BELOW_CONFIDENCE, NO_BOX, WEAK_BLOCK, READ_AS_WORN, BOTH]
# Systems whose misses are counted, with the raw record and PPE settings each one uses.
CASCADES = {"S": ("s", False), "S2": ("s2", True)}


def miss_cause(boxes: list[PPEBox], worker: Box, item: str, cfg: dict) -> str:
    """The cause of a missed `item` on a judged worker, read from the same boxes and bands as
    `decide`, so each miss has exactly one cause."""
    top, h = worker.y1, worker.height
    head = (top, top + cfg["head_region_fraction"] * h)
    torso = (top + cfg["torso_region"][0] * h, top + cfg["torso_region"][1] * h)

    def best(name: str, rows: tuple[float, float]) -> float:
        return max(
            (
                b.confidence
                for b in boxes
                if b.item == name
                and worker.x1 <= (b.box.x1 + b.box.x2) / 2 <= worker.x2
                and rows[0] <= (b.box.y1 + b.box.y2) / 2 <= rows[1]
            ),
            default=0.0,
        )

    floor, weak = cfg["min_box_confidence"], cfg["weak_box_confidence"]
    if item == "helmet":
        missing = max(best("no_helmet", head), best("head", head))
        worn = best("helmet", head)
    else:
        worn = best("vest", torso)
        missing = best("no_vest", torso)
        if cfg["missing_vest_means_not_wearing"] and worn < floor:
            missing = max(missing, best("person", (top, worker.y2)))
    if worn >= floor:
        return BOTH if missing >= floor else READ_AS_WORN
    if missing >= floor and worn >= weak:
        return WEAK_BLOCK
    return BELOW_CONFIDENCE if missing > 0 else NO_BOX


def count_misses(images: dict[str, dict], system: str, base_ppe: dict) -> dict[str, Counter]:
    """Per item, the cause of every labelled missing item the system did not call not wearing.
    Judged workers give the misses in the results table; labelled missing items outside every
    judged worker are counted per label box as not detected or failed the gate."""
    key, missing_vest = CASCADES[system]
    cfg = ppe_cfg(base_ppe, 0.25, missing_vest)
    out = {"helmet": Counter(), "vest": Counter()}
    for rec in images.values():
        r = rec[key]
        dets = dets_of(r["det"])
        judged = []
        for k, i in enumerate(r["passed"]):
            box = dets[i].box
            judged.append(box)
            region = Box(*r["regions"][k])
            worker = Box(
                box.x1 - region.x1, box.y1 - region.y1, box.x2 - region.x1, box.y2 - region.y1
            )
            boxes = ppe_boxes(r["chd"][k])
            states = dict(zip(("helmet", "vest"), decide(boxes, worker, cfg), strict=True))
            truth = truth_of(box, rec["labels"])
            for item in ("helmet", "vest"):
                if truth[item] == "no" and states[item] is not NW:
                    out[item][miss_cause(boxes, worker, item, cfg)] += 1
        people = [d.box for d in dets if d.label == "person"]
        for c, x1, y1, x2, y2 in rec["labels"]:
            item, state = CLASSES[c]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

            def inside(b: Box, cx: float = cx, cy: float = cy) -> bool:
                return b.x1 <= cx <= b.x2 and b.y1 <= cy <= b.y2

            if state == "no" and not any(inside(b) for b in judged):
                out[item][FAILED_GATE if any(inside(b) for b in people) else NOT_DETECTED] += 1
    return out


def regated(rec: dict, min_height: int) -> dict:
    """A record judged as if the size gate were `min_height`: the workers both gates pass. The
    gate only grows stricter, so their crops and PPE boxes are already in the record."""
    from edge_camera.gate import QualityGate

    cfg = load_config(CONFIG)
    cfg["quality_gate"]["min_box_height_px"] = min_height
    dets = dets_of(rec["det"])
    passed = {dets.index(r.detection) for r in QualityGate(cfg).judge(dets) if r.passed}
    keep = [k for k, i in enumerate(rec["passed"]) if i in passed]
    return {
        "det": rec["det"],
        "passed": [rec["passed"][k] for k in keep],
        "regions": [rec["regions"][k] for k in keep],
        "chd": [rec["chd"][k] for k in keep],
    }


def ablation_steps(base_ppe: dict) -> list[tuple[str, Callable[[dict], list[Worker]]]]:
    """S to S2 one change at a time; each step adds one change to the step before."""
    plain = ppe_cfg(base_ppe, 0.25, False)
    vest = ppe_cfg(base_ppe, 0.25, True)
    return [
        ("S: 640 px detector, 80 px gate", lambda r: crop_workers(r["s"], "chd", plain)),
        ("+ missing vest read as not wearing", lambda r: crop_workers(r["s"], "chd", vest)),
        (
            "+ 800 px detector",
            lambda r: crop_workers(regated(r["s2"], 80), "chd", vest),
        ),
        ("+ 40 px gate = S2", lambda r: crop_workers(r["s2"], "chd", vest)),
    ]


def ablation_table(raw: dict) -> str:
    """Caught and false alarms after each change, and the change each step makes (points, 95%
    bootstrap interval over images, the same draw for both steps)."""
    images = raw["images"]
    steps = ablation_steps(load_config(CONFIG)["ppe"])
    rows = [
        "| Step | Caught | False alarms | Caught, change in points (95%) "
        "| False alarms, change in points (95%) |",
        "|---|---|---|---|---|",
    ]
    before = None
    for name, fn in steps:
        s = score_system(images, fn)
        counts = image_counts(images, fn)
        change = ("", "")
        if before is not None:
            boot_c, boot_f = bootstrap_rates(counts, before)
            ta, tb = counts.sum(0), before.sum(0)
            change = (
                difference(boot_c, ta[0] / ta[1] - tb[0] / tb[1]),
                difference(boot_f, ta[2] / ta[3] - tb[2] / tb[3]),
            )
        rows.append(
            f"| {name} | {s.caught:,} of {s.not_wearing:,} = {interval(s.caught, s.not_wearing)} "
            f"| {s.false_alarms} of {s.wearing:,} = {interval(s.false_alarms, s.wearing)} "
            f"| {change[0]} | {change[1]} |"
        )
        before = counts
    return "\n".join(rows)


def misses_table(raw: dict) -> str:
    base_ppe = load_config(CONFIG)["ppe"]
    counts = {s: count_misses(raw["images"], s, base_ppe) for s in CASCADES}
    columns = [(s, item) for s in CASCADES for item in ("helmet", "vest")]
    rows = [
        "| Cause | " + " | ".join(f"{s} {item}" for s, item in columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for cause in CAUSES:
        rows.append(
            f"| {cause} | " + " | ".join(str(counts[s][i][cause]) for s, i in columns) + " |"
        )
    judged = [sum(counts[s][i][c] for c in CAUSES[2:]) for s, i in columns]
    rows.append("| missed on judged workers | " + " | ".join(map(str, judged)) + " |")
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------
# The dataset on disk


def image_list(dataset: Path, gdut: Path | None) -> list[tuple[str, str, Path, Path]]:
    """(label file name, source, image path, label path) for every image that is on disk; with
    no `gdut` folder, only the author photos."""
    manifest = csv.DictReader(open(dataset / "provenance_manifest.csv", encoding="utf-8-sig"))
    out = []
    for r in manifest:
        split = "train" if r["split"] == "train" else "valid"
        name = r["label_filename"]
        author = r["source_dataset"].startswith("Author")
        if not author and gdut is None:
            continue
        images = (dataset / AUTHOR_DIR if author else gdut) / split / "images"
        image = images / (name[:-4] + ".jpg")
        label = dataset / AUTHOR_DIR / split / "labels" / name
        if image.exists() and label.exists():
            out.append((name, r["source_dataset"], image, label))
    return out


def prepare(dataset: Path, gdut_zip: Path, out: Path) -> None:
    """Resize the GDUT-HWD images the dataset labels to 640 x 640 and name them as their labels."""
    manifest = csv.DictReader(open(dataset / "provenance_manifest.csv", encoding="utf-8-sig"))
    rows = [r for r in manifest if r["source_dataset"] == "GDUT-HWD"]
    z = zipfile.ZipFile(gdut_zip)
    by_name = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".jpg")}
    done = 0
    for r in rows:
        split = "train" if r["split"] == "train" else "valid"
        folder = out / split / "images"
        folder.mkdir(parents=True, exist_ok=True)
        image = cv2.imdecode(np.frombuffer(z.read(by_name[r["original_filename"]]), np.uint8), 1)
        cv2.imwrite(
            str(folder / (r["label_filename"][:-4] + ".jpg")),
            cv2.resize(image, (640, 640), interpolation=cv2.INTER_AREA),
        )
        done += 1
    print(f"{done} GDUT-HWD images written to {out}")


# ----------------------------------------------------------------------------------------------
# Running the models


class Stack:
    """The models of every system, loaded once."""

    def __init__(self, with_clip: bool = True) -> None:
        from edge_camera.detector import ExportedDetector
        from edge_camera.gate import QualityGate
        from edge_camera.ppe_model import PPEModel

        self.cfg_s2 = self.config(800, 40)
        self.cfg_s = self.config(640, 80)
        self.det_s2 = ExportedDetector(
            DETECTORS / "yoloe26n_v2_800.onnx", dict(self.cfg_s2["detector"])
        )
        self.det_s = ExportedDetector(DETECTORS / "yoloe26n_v2.onnx", dict(self.cfg_s["detector"]))
        self.gate_s2, self.gate_s = QualityGate(self.cfg_s2), QualityGate(self.cfg_s)
        self.chd = PPEModel(PPE_MODELS / "chd.onnx")
        self.zs_n = PPEModel(PPE_MODELS / "yoloe26n_zs.onnx")
        self.zs_s = PPEModel(PPE_MODELS / "yoloe26s_zs.onnx")
        self.clip = ClipEncoder() if with_clip else None

    @staticmethod
    def config(size: int, gate: int) -> dict:
        cfg = load_config(CONFIG)
        cfg["detector"]["input_size"] = size
        cfg["quality_gate"]["min_box_height_px"] = gate
        return cfg

    def workers(
        self, frame: np.ndarray, index: int, detector, gate, cfg
    ) -> tuple[dict, list[Detection], list]:
        from edge_camera.pipeline import crops_for

        dets = detector.detect(frame, index)
        passed = [r.detection for r in gate.judge(dets) if r.passed]
        rec: dict[str, Any] = {
            "det": det_rows(dets),
            "passed": [dets.index(p) for p in passed],
            "regions": [],
        }
        regions = crops_for(frame, passed, cfg["ppe"]["crop_padding"]) if passed else []
        rec["regions"] = [[round(v, 1) for v in r.as_list()] for r, _ in regions]
        return rec, passed, regions

    def run_image(self, frame: np.ndarray, index: int) -> dict:
        size = self.cfg_s["ppe"]["crop_size"]
        s2, passed2, regions2 = self.workers(frame, index, self.det_s2, self.gate_s2, self.cfg_s2)
        s2["chd"] = (
            [ppe_rows(b) for b in self.chd.detect([v for _, v in regions2], size)]
            if passed2
            else []
        )
        s, passed, regions = self.workers(frame, index, self.det_s, self.gate_s, self.cfg_s)
        views = [v for _, v in regions]
        s["chd"] = [ppe_rows(b) for b in self.chd.detect(views, size)] if passed else []
        s["zs_n"] = [ppe_rows(b) for b in self.zs_n.detect(views, size)] if passed else []
        s["colour"] = [list(colour_features(frame, p.box, self.cfg_s["ppe"])) for p in passed]
        rec = {"s2": s2, "s": s, "ff_zs_s": ppe_rows(self.zs_s.detect([frame], 640)[0])}
        rec["clip"] = (
            self.clip.embed_workers(frame, [p.box for p in passed])
            if self.clip and passed
            else None
        )
        return rec


class ClipEncoder:
    """TinyCLIP image half on the head crop and the torso crop of each worker."""

    def __init__(self) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        torch.set_num_threads(4)
        self.torch = torch
        self.proc = CLIPProcessor.from_pretrained(TINYCLIP)
        self.model = CLIPModel.from_pretrained(TINYCLIP).eval()

    @staticmethod
    def _tensor(x):
        return x if hasattr(x, "norm") else x.pooler_output

    def text(self) -> dict[str, np.ndarray]:
        out = {}
        with self.torch.no_grad():
            for item, phrases in PHRASES.items():
                t = self._tensor(
                    self.model.get_text_features(
                        **self.proc(text=phrases, return_tensors="pt", padding=True)
                    )
                )
                out[item] = self.torch.nn.functional.normalize(t, dim=-1).numpy()
        return out

    def image_parameters(self) -> int:
        return sum(p.numel() for p in self.model.vision_model.parameters())

    def embed(self, images) -> np.ndarray:
        with self.torch.no_grad():
            f = self._tensor(
                self.model.get_image_features(**self.proc(images=images, return_tensors="pt"))
            )
            return self.torch.nn.functional.normalize(f, dim=-1).numpy()

    def embed_workers(self, frame: np.ndarray, boxes: list[Box]) -> dict[str, np.ndarray]:
        return {
            "head": self.embed(self.strips(frame, boxes, 0.0, 0.4)),
            "torso": self.embed(self.strips(frame, boxes, 0.2, 0.8)),
        }

    @staticmethod
    def strips(frame: np.ndarray, boxes: list[Box], lo: float, hi: float) -> list:
        from PIL import Image

        out = []
        for box in boxes:
            h, pad = box.height, 0.1 * box.width
            a, b = int(max(0, box.y1 + lo * h)), int(min(frame.shape[0], box.y1 + hi * h))
            c, d = int(max(0, box.x1 - pad)), int(min(frame.shape[1], box.x2 + pad))
            out.append(
                Image.fromarray(
                    cv2.cvtColor(frame[a : max(b, a + 2), c : max(d, c + 2)], cv2.COLOR_BGR2RGB)
                )
            )
        return out


def run(dataset: Path, gdut: Path | None, out: Path, limit: int | None, with_clip: bool) -> None:
    stack = Stack(with_clip)
    images = {}
    started = time.time()
    for n, (name, source, image, label) in enumerate(image_list(dataset, gdut)[:limit], 1):
        rec = stack.run_image(cv2.imread(str(image)), n)
        rec.update(source=source, labels=read_labels(label))
        images[name] = rec
        if n % 200 == 0:
            print(f"{n} images, {time.time() - started:.0f} s", flush=True)
    text = stack.clip.text() if stack.clip else {}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps({"text": text, "images": images}))
    print(f"{len(images)} images saved to {out}")


# ----------------------------------------------------------------------------------------------
# Size and latency


def timing(dataset: Path, gdut: Path, count: int = 100) -> str:
    stack = Stack(True)
    paths = [p for _, _, p, _ in image_list(dataset, gdut)]
    random.seed(7)
    frames = [cv2.imread(str(p)) for p in random.sample(paths, count + 5)]
    size = stack.cfg_s["ppe"]["crop_size"]

    def cascade(det, gate, cfg, ppe):
        def f(img, n):
            _, passed, regions = stack.workers(img, n, det, gate, cfg)
            if passed:
                ppe.detect([v for _, v in regions], size)

        return f

    def colour(img, n):
        _, passed, _ = stack.workers(img, n, stack.det_s, stack.gate_s, stack.cfg_s)
        for p in passed:
            colour_features(img, p.box, stack.cfg_s["ppe"])

    def tiny(img, n):
        _, passed, _ = stack.workers(img, n, stack.det_s, stack.gate_s, stack.cfg_s)
        if passed:
            stack.clip.embed_workers(img, [p.box for p in passed])

    mb = lambda *files: sum(f.stat().st_size for f in files) / 1048576  # noqa: E731
    d2, d1 = DETECTORS / "yoloe26n_v2_800.onnx", DETECTORS / "yoloe26n_v2.onnx"
    clip_mb = stack.clip.image_parameters() * 4 / 1048576
    table = {
        "S2": (
            cascade(stack.det_s2, stack.gate_s2, stack.cfg_s2, stack.chd),
            mb(d2, PPE_MODELS / "chd.onnx"),
        ),
        "S": (
            cascade(stack.det_s, stack.gate_s, stack.cfg_s, stack.chd),
            mb(d1, PPE_MODELS / "chd.onnx"),
        ),
        "TinyCLIP zero-shot": (tiny, mb(d1) + clip_mb),
        "B1 colour rule": (colour, mb(d1)),
        "B3 YOLOE-26n on crops": (
            cascade(stack.det_s, stack.gate_s, stack.cfg_s, stack.zs_n),
            mb(d1, PPE_MODELS / "yoloe26n_zs.onnx"),
        ),
        "B4 YOLOE-26s whole frame": (
            lambda img, n: stack.zs_s.detect([img], 640),
            mb(PPE_MODELS / "yoloe26s_zs.onnx"),
        ),
    }
    rows = ["| System | Size (MB) | Latency (ms per image) |", "|---|---|---|"]
    for name, (fn, size_mb) in table.items():
        for i in range(5):
            fn(frames[i], i)
        times = []
        for i, img in enumerate(frames[5:], 5):
            t = time.perf_counter()
            fn(img, i)
            times.append((time.perf_counter() - t) * 1000)
        rows.append(f"| {name} | {size_mb:.1f} | {statistics.median(times):.0f} |")
    return "\n".join(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare", help="resize the GDUT-HWD images the dataset labels")
    a.add_argument("--dataset", type=Path, required=True, help="the unzipped Mendeley download")
    a.add_argument("--gdut-zip", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("run", help="run the models on every image and save their outputs")
    b.add_argument("--dataset", type=Path, required=True)
    b.add_argument(
        "--gdut", type=Path, help="the --out of prepare; without it, the 200 author photos"
    )
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--limit", type=int, help="only the first N images")
    b.add_argument("--no-clip", action="store_true", help="skip TinyCLIP")
    c = sub.add_parser("score", help="print the results table from the saved outputs")
    c.add_argument("--raw", type=Path, required=True)
    c.add_argument("--source", help="only images whose source starts with this, e.g. GDUT-HWD")
    e = sub.add_parser("compare", help="paired tests of S2 and S against each baseline")
    e.add_argument("--raw", type=Path, required=True)
    m = sub.add_parser("misses", help="the cause of every missed item of S and S2")
    m.add_argument("--raw", type=Path, required=True)
    g = sub.add_parser("ablation", help="S to S2 one change at a time")
    g.add_argument("--raw", type=Path, required=True)
    d = sub.add_parser("time", help="size and latency of each system on this machine")
    d.add_argument("--dataset", type=Path, required=True)
    d.add_argument("--gdut", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "prepare":
        prepare(args.dataset, args.gdut_zip, args.out)
    elif args.cmd == "run":
        run(args.dataset, args.gdut, args.out, args.limit, not args.no_clip)
    elif args.cmd == "score":
        print(results_table(pickle.loads(args.raw.read_bytes()), args.source))
    elif args.cmd == "compare":
        print(compare_table(pickle.loads(args.raw.read_bytes())))
    elif args.cmd == "misses":
        print(misses_table(pickle.loads(args.raw.read_bytes())))
    elif args.cmd == "ablation":
        print(ablation_table(pickle.loads(args.raw.read_bytes())))
    else:
        print(timing(args.dataset, args.gdut))


if __name__ == "__main__":
    main()
