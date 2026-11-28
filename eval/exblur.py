"""Pose accuracy on captured ExBlur as sharp views are swapped for their real blurry exposures.

Each of the eight ExBlur scenes contributes ten paired viewpoints: a sharp image and the captured
long exposure from the same camera. Every input starts sharp (0/10). Each step replaces one more
view with its blurry exposure, keeping earlier replacements, up to 5/10. View 0 stays sharp. Each
scene uses nine replacement orders, rotations of one seeded permutation of views 1-9, so at each
count every eligible view is blurry in the same number of trials. Scores are all-pair relative pose
AUC@3/30 against the released per-view poses, also split into sharp-sharp, sharp-blurry and
blurry-blurry pairs. ExBlur has no per-pixel depth target, so this is pose-only.

    python eval/exblur.py prepare                       # freeze the ten views per scene
    python eval/exblur.py run --smoke --model original  # 6 passes on bench
    python eval/exblur.py run                           # original + every blur-study recipe
    python eval/exblur.py compare                       # paired deltas with scene bootstrap CIs

Each model's rows are stored in ``<output-dir>/<stage>/<model>.csv``, so later runs can add models
to the same directory. After each run ``<stage>_per_scene.csv`` and ``<stage>_summary.csv`` are
rebuilt from every stored model. The summary averages placements within each scene, then weights
scenes equally. This module replaces the runner embedded in EXBLUR_EVALUATION.md and gives the
same placements and scores.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from evaluate import REPOSITORY

# Images per scene in the real ExBlur release (``images/`` and ``images_sharp/``).
SCENES = dict(bench=36, camellia=34, dragon=23, jars=24, jars2=26,
              postbox=25, stone_lantern=33, sunflowers=43)
NUM_VIEWS = 10
MAX_BLURRED = 5
ORDERS = NUM_VIEWS - 1
PAIRS = np.array(list(combinations(range(NUM_VIEWS), 2)))
PAIR_GROUPS = (("all", None), ("clean_clean", 0), ("mixed_pair", 1), ("blur_blur", 2))
METRICS = ("AUC@3", "AUC@30")
SCORE_COLUMNS = tuple(f"{group}_{metric}" for group, _ in PAIR_GROUPS for metric in METRICS)
DETAIL_FIELDS = ("model", "scene", "order_id", "blurred_views", "blurred_positions",
                 "pose_pairs") + SCORE_COLUMNS
SUMMARY_REFERENCES = ("original", "clean")
ROWS_PER_SCENE = {"smoke": 1 + MAX_BLURRED, "mixed": 1 + ORDERS * MAX_BLURRED}
ORIGINAL_CHECKPOINT = REPOSITORY / "checkpoint/vggt_omega_1b_416_reproduce.pt"
DEFAULT_OUTPUT = REPOSITORY / "outputs/blur_study/exblur"
# Study comparisons listed first in ``compare``'s default pairs: (recipe, reference).
STUDY_PAIRS = (("variable_random_width", "variable"),
               ("ramped_random_width", "variable_random_width"))


def study_recipes() -> tuple[str, ...]:
    # Loaded by path: REPOSITORY/data (the datasets folder) would shadow ``import data``.
    path = REPOSITORY / "training/data/blur_schedule.py"
    spec = importlib.util.spec_from_file_location("blur_schedule", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return tuple(module.RECIPES)


def digest(path: Path, chunk: int = 1 << 24) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            sha.update(block)
    return sha.hexdigest()


def write_csv(path: Path, rows: list[dict], fieldnames=None) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read_detail(path: Path) -> list[dict]:
    """Read per-placement rows back with their original types (floats round-trip exactly)."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("order_id", "blurred_views", "pose_pairs"):
            row[key] = int(row[key])
        for key in SCORE_COLUMNS:
            row[key] = float(row[key]) if row[key] != "" else None
    return rows


# --------------------------------------------------------------------------- manifest

def prepare(data_root: Path, output_dir: Path) -> dict:
    """Freeze ten evenly spaced non-holdout viewpoints per scene with their reference poses.

    Writes ``views.json`` (image names, SHA-256 of both exposures, OpenCV world-to-camera matrices)
    and ``input-check.jpg``, one sharp/blurry thumbnail pair per scene for a visual check.
    """
    views = {}
    preview = Image.new("RGB", (440, 112 * len(SCENES)), "white")
    draw = ImageDraw.Draw(preview)
    for row, (scene, count) in enumerate(SCENES.items()):
        folder = data_root / scene
        names = sorted(p.name for p in (folder / "images").glob("*.png"))
        sharp_names = sorted(p.name for p in (folder / "images_sharp").glob("*.png"))
        poses = np.load(folder / "poses_bounds.npy", allow_pickle=False)
        if names != sharp_names or len(names) != count:
            raise ValueError(f"{folder}: expected {count} paired images in images/ and images_sharp/, "
                             f"found {len(names)} and {len(sharp_names)}")
        if poses.shape != (count, 17) or not np.isfinite(poses).all():
            raise ValueError(f"{folder}/poses_bounds.npy: expected {count} finite rows of 17 values")
        holdout = set(map(int, (folder / "test.txt").read_text().split()))
        if not holdout or not holdout <= set(range(count)):
            raise ValueError(f"{folder}/test.txt: bad holdout indices {sorted(holdout)}")
        eligible = sorted(set(range(count)) - holdout)
        ids = np.array(eligible)[np.linspace(0, len(eligible) - 1, NUM_VIEWS).round().astype(int)]
        assert len(set(ids)) == NUM_VIEWS, scene
        views[scene] = []
        for j, idx in enumerate(ids):
            # LLFF columns are down, right, back, centre. Reorder to right, down, forward (OpenCV).
            raw = poses[idx, :15].reshape(3, 5)
            c2w = np.eye(4)
            c2w[:3] = np.column_stack((raw[:, 1], raw[:, 0], -raw[:, 2], raw[:, 3]))
            rot = c2w[:3, :3]
            assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-4), scene
            assert np.isclose(np.linalg.det(rot), 1, atol=1e-4), scene
            image = names[idx]
            entry = dict(id=int(idx), image=image, w2c=np.linalg.inv(c2w).tolist())
            for side, key in enumerate(("images_sharp", "images")):
                path = folder / key / image
                entry[key + "_sha256"] = digest(path)
                if j == 0:
                    with Image.open(path) as im:
                        thumb = ImageOps.contain(im.convert("RGB"), (210, 88))
                    origin = (side * 220, row * 112)
                    preview.paste(thumb, origin)
                    draw.text((origin[0], origin[1] + 89), f"{scene}  {key}", fill="black")
            if entry["images_sha256"] == entry["images_sharp_sha256"]:
                raise ValueError(f"{scene}/{image}: blurry and sharp files are identical")
            views[scene].append(entry)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "views.json").open("x") as f:
        json.dump(views, f, indent=2)
    preview.save(output_dir / "input-check.jpg")
    print(f"Prepared {len(views)} scenes, {len(views) * NUM_VIEWS} paired viewpoints in {output_dir}",
          flush=True)
    return views


def load_views(output_dir: Path, data_root: Path, views_file: Path | None) -> dict:
    """Use ``<output-dir>/views.json``, copying ``--views`` there or preparing it when absent."""
    manifest = output_dir / "views.json"
    if views_file is not None:
        frozen = json.loads(views_file.read_text())
        if manifest.exists() and json.loads(manifest.read_text()) != frozen:
            raise ValueError(f"{manifest} differs from --views {views_file}")
        if not manifest.exists():
            output_dir.mkdir(parents=True, exist_ok=True)
            manifest.write_text(views_file.read_text())
    if not manifest.exists():
        return prepare(data_root, output_dir)
    views = json.loads(manifest.read_text())
    if set(views) != set(SCENES) or any(len(v) != NUM_VIEWS for v in views.values()):
        raise ValueError(f"{manifest} must list {NUM_VIEWS} views for each of {sorted(SCENES)}")
    return views


def placements(stage: str, scene: str):
    """Yield (order_id, blurred positions): the sharp baseline, then nested replacements."""
    yield -1, ()
    order = list(range(1, NUM_VIEWS))
    random.Random("exblur-42-" + scene).shuffle(order)
    cycle = order * 2
    for i in range(1 if stage == "smoke" else ORDERS):
        for k in range(1, MAX_BLURRED + 1):
            yield i, tuple(cycle[i:i + k])


def placement_signatures(stage: str, scenes) -> set[tuple]:
    return {(scene, order_id, len(mask), " ".join(map(str, mask)))
            for scene in scenes for order_id, mask in placements(stage, scene)}


# --------------------------------------------------------------------------- evaluation

def evaluate_model(model: str, checkpoint: Path, views: dict, scenes, stage: str,
                   data_root: Path, device: str) -> list[dict]:
    from metrics import pose_errors, pose_metrics
    from model import Predictor

    predictor = Predictor(str(checkpoint), device)
    rows = []
    for scene in scenes:
        entries = views[scene]
        target = np.array([v["w2c"] for v in entries])
        for order_id, mask in placements(stage, scene):
            paths = [str(data_root / scene / ("images" if j in mask else "images_sharp") / v["image"])
                     for j, v in enumerate(entries)]
            _, pred, _ = predictor.predict(paths)
            assert pred.shape == target.shape and np.isfinite(pred).all()
            r, t = pose_errors(pred, target)
            assert len(r) == len(t) == len(PAIRS) and np.isfinite([r, t]).all()
            blurred_in_pair = np.isin(PAIRS, mask).sum(axis=1)
            result = dict(model=model, scene=scene, order_id=order_id, blurred_views=len(mask),
                          blurred_positions=" ".join(map(str, mask)), pose_pairs=len(r))
            for group, blurred in PAIR_GROUPS:
                keep = blurred_in_pair >= 0 if blurred is None else blurred_in_pair == blurred
                auc = pose_metrics(r[keep], t[keep]) if keep.any() else {}
                for metric in METRICS:
                    result[f"{group}_{metric}"] = auc.get(metric)
            rows.append(result)
        print(stage, model, scene, "complete", flush=True)
    del predictor
    return rows


def summarize(rows: list[dict], scenes) -> list[dict]:
    """One row per (model, blurred_views): placements averaged per scene, scenes weighted equally."""
    scenes = list(scenes)
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row["model"], row["blurred_views"], row["scene"]].append(row)
    models = list(dict.fromkeys(row["model"] for row in rows))
    summary = {}
    for model, count, _ in by_scene:
        if (model, count) in summary:
            continue
        result = dict(model=model, blurred_views=count, scenes=len(scenes))
        for key in SCORE_COLUMNS:
            scores = [[x[key] for x in by_scene[model, count, s] if x[key] is not None] for s in scenes]
            assert all(scores) or not any(scores), (model, count, key)
            result[key] = fmean(fmean(values) for values in scores) if all(scores) else None
        summary[model, count] = result
    for (model, count), row in summary.items():
        for metric in ("all_AUC@3", "all_AUC@30"):
            row[f"{metric}_vs_0_blurred_pp"] = row[metric] - summary[model, 0][metric]
            row[f"{metric}_vs_previous_count_pp"] = (
                row[metric] - summary[model, count - 1][metric] if count else None)
        for ref in SUMMARY_REFERENCES:
            if ref in models:
                for metric in ("all_AUC@3", "all_AUC@30"):
                    row[f"{metric}_vs_{ref}_pp"] = row[metric] - summary[ref, count][metric]
    return list(summary.values())


def resolve_models(specs, checkpoint_dir: Path) -> dict[str, Path]:
    models = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not name or "/" in name or "\\" in name:
            raise SystemExit(f"Bad --model {spec!r}: use NAME or NAME=PATH")
        if sep:
            models[name] = Path(path)
        elif name == "original":
            models[name] = ORIGINAL_CHECKPOINT
        else:
            models[name] = checkpoint_dir / f"{name}.pt"
    missing = [f"{name}: {path}" for name, path in models.items() if not path.is_file()]
    if missing:
        raise SystemExit("Missing checkpoints (pass NAME=PATH to point elsewhere):\n  " + "\n  ".join(missing))
    return models


def run(args) -> None:
    stage = "smoke" if args.smoke else "mixed"
    output_dir = args.output_dir.resolve()
    models = resolve_models(args.model or ["original", *study_recipes()], args.checkpoint_dir)
    views = load_views(output_dir, args.data_root, args.views)
    scenes = ["bench"] if stage == "smoke" else list(SCENES)
    for scene in scenes:
        for v in views[scene]:
            for key in ("images", "images_sharp"):
                if digest(args.data_root / scene / key / v["image"]) != v[key + "_sha256"]:
                    raise ValueError(f"{args.data_root / scene / key / v['image']} does not match views.json")

    registry_path = output_dir / "checkpoints.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    stage_dir = output_dir / stage
    stage_dir.mkdir(exist_ok=True)
    for model, checkpoint in models.items():
        sha = digest(checkpoint)
        detail = stage_dir / f"{model}.csv"
        known = registry.get(model)
        if detail.exists() and not args.overwrite:
            if known and known["sha256"] != sha:
                raise SystemExit(f"{detail} was scored with other weights ({known['path']}); "
                                 "pass --overwrite to replace it")
            print(f"{stage} {model}: already scored in {detail}; skipping (--overwrite to redo)", flush=True)
            continue
        rows = evaluate_model(model, checkpoint, views, scenes, stage, args.data_root, args.device)
        assert len(rows) == len(scenes) * ROWS_PER_SCENE[stage]
        write_csv(detail, rows, DETAIL_FIELDS)
        registry[model] = {"path": str(checkpoint.resolve()), "sha256": sha}
        registry_path.write_text(json.dumps(registry, indent=2) + "\n")

    # Rebuild the combined tables from every model stored in this directory.
    stored = {p.stem for p in stage_dir.glob("*.csv")}
    order = [m for m in registry if m in stored] + sorted(stored - set(registry))
    rows = [row for model in order for row in read_detail(stage_dir / f"{model}.csv")]
    expected = placement_signatures(stage, scenes)
    for model in order:
        got = [(r["scene"], r["order_id"], r["blurred_views"], r["blurred_positions"])
               for r in rows if r["model"] == model]
        if len(got) != len(expected) or set(got) != expected:
            raise ValueError(f"{stage_dir / model}.csv does not hold this protocol's placements")
    write_csv(output_dir / f"{stage}_per_scene.csv", rows, DETAIL_FIELDS)
    summary = summarize(rows, scenes)
    write_csv(output_dir / f"{stage}_summary.csv", summary)
    print(f"Wrote {len(rows)} placement rows and {len(summary)} summary rows for {len(order)} models "
          f"to {output_dir}", flush=True)


# --------------------------------------------------------------------------- comparison

def default_pairs(models) -> list[tuple[str, str]]:
    pairs = [p for p in STUDY_PAIRS if p[0] in models and p[1] in models]
    for ref in SUMMARY_REFERENCES:
        if ref in models:
            pairs += [(m, ref) for m in models if m not in SUMMARY_REFERENCES or
                      (ref == "original" and m == "clean")]
    return list(dict.fromkeys(pairs))


def compare(args) -> None:
    dirs = [d.resolve() for d in (args.results or [args.output_dir])]
    views, rows, source = None, [], {}
    for d in dirs:
        dir_views = json.loads((d / "views.json").read_text())
        if views is not None and dir_views != views:
            raise SystemExit(f"{d}/views.json differs from {dirs[0]}/views.json; results are not comparable")
        views = dir_views
        for row in read_detail(d / "mixed_per_scene.csv"):
            if source.setdefault(row["model"], d) != d:
                raise SystemExit(f"Model {row['model']!r} appears in both {source[row['model']]} and {d}")
            rows.append(row)
    models = list(source)
    expected = placement_signatures("mixed", SCENES)
    for model in models:
        got = [(r["scene"], r["order_id"], r["blurred_views"], r["blurred_positions"])
               for r in rows if r["model"] == model]
        if len(got) != len(expected) or set(got) != expected:
            raise SystemExit(f"{source[model]}: {model} does not hold this protocol's placements")
    unknown = set(args.exclude_scenes) - set(SCENES)
    if unknown:
        raise SystemExit(f"Unknown scenes: {sorted(unknown)}")
    scenes = [s for s in SCENES if s not in args.exclude_scenes]
    rows = [r for r in rows if r["scene"] in scenes]
    pairs = [tuple(p.split(":")) for p in args.pair] if args.pair else default_pairs(models)
    if not pairs:
        print(f"No default pairs among models {models}; pass --pair RECIPE:REFERENCE")
        return
    for pair in pairs:
        if len(pair) != 2 or not set(pair) <= set(models):
            raise SystemExit(f"Bad --pair {':'.join(pair)}; available models: {', '.join(models)}")

    lookup = {(r["model"], r["blurred_views"]): r for r in summarize(rows, scenes)}
    scene_scores = defaultdict(list)
    for r in rows:
        scene_scores[r["model"], r["blurred_views"], r["scene"]].append(r)
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, len(scenes), size=(args.bootstrap, len(scenes))) if args.bootstrap else None

    def per_scene(model, metric, counts):
        """Scene scores averaged over placements, then over the given blur counts."""
        values = []
        for s in scenes:
            by_count = [[x[metric] for x in scene_scores[model, k, s] if x[metric] is not None]
                        for k in counts]
            by_count = [fmean(v) for v in by_count if v]
            values.append(fmean(by_count) if by_count else np.nan)
        return np.array(values)

    out = []
    for recipe, reference in pairs:
        for metric in args.metrics:
            pairs_by_count = [(lookup[recipe, k][metric], lookup[reference, k][metric])
                              for k in range(MAX_BLURRED + 1)]
            labels = [(k, [k], pairs_by_count[k]) for k in range(MAX_BLURRED + 1)]
            available = [p for p in pairs_by_count[1:] if None not in p]
            if available:
                labels.append(("mean_1_to_5", range(1, MAX_BLURRED + 1),
                               tuple(map(fmean, zip(*available)))))
            for label, counts, (score, ref_score) in labels:
                row = dict(recipe=recipe, reference=reference, metric=metric, blurred_views=label,
                           score=score, reference_score=ref_score,
                           delta_pp=None if None in (score, ref_score) else score - ref_score,
                           delta_ci95_low=None, delta_ci95_high=None, scenes_better=None,
                           scenes=len(scenes))
                if row["delta_pp"] is not None:
                    delta = per_scene(recipe, metric, counts) - per_scene(reference, metric, counts)
                    row["scenes_better"] = int((delta > 0).sum())
                    if draws is not None:
                        low, high = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                        row["delta_ci95_low"], row["delta_ci95_high"] = float(low), float(high)
                out.append(row)
    output = args.output or dirs[0] / (
        "comparisons.csv" if not args.exclude_scenes
        else f"comparisons_without_{'_'.join(sorted(args.exclude_scenes))}.csv")
    write_csv(output, out)
    print(f"Wrote {len(out)} rows for {len(pairs)} pairs over {len(scenes)} scenes to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help=f"results directory (default {DEFAULT_OUTPUT.relative_to(REPOSITORY)})")
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--data-root", type=Path, default=REPOSITORY / "data/exblur",
                      help="folder holding the eight real ExBlur scene folders")

    p = sub.add_parser("prepare", parents=[common, data], help="freeze views.json and input-check.jpg")
    p.set_defaults(func=lambda a: prepare(a.data_root, a.output_dir.resolve()))

    p = sub.add_parser("run", parents=[common, data], help="score checkpoints")
    p.add_argument("--model", action="append", metavar="NAME[=PATH]",
                   help="repeatable. NAME alone means checkpoint/vggt_omega_1b_416_reproduce.pt for "
                        "'original', else <checkpoint-dir>/NAME.pt (default: original and every "
                        "recipe in training/data/blur_schedule.py)")
    p.add_argument("--checkpoint-dir", type=Path, default=REPOSITORY / "checkpoint/blur_study")
    p.add_argument("--views", type=Path, help="reuse a frozen views.json, e.g. from an archived run")
    p.add_argument("--smoke", action="store_true",
                   help="bench only, one replacement order: 6 passes per model, written as smoke_*")
    p.add_argument("--overwrite", action="store_true", help="rescore models already stored")
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=run)

    p = sub.add_parser("compare", parents=[common], help="paired recipe-minus-reference deltas")
    p.add_argument("--results", type=Path, nargs="+",
                   help="one or more results directories to combine (default --output-dir); each "
                        "needs views.json and mixed_per_scene.csv, and the views must match")
    p.add_argument("--pair", action="append", metavar="RECIPE:REFERENCE",
                   help="repeatable (default: the random-width study pairs, then every model "
                        "against original and clean)")
    p.add_argument("--metrics", nargs="+", default=["all_AUC@3", "all_AUC@30"], choices=SCORE_COLUMNS)
    p.add_argument("--exclude-scenes", nargs="+", default=[], metavar="SCENE",
                   help="e.g. stone_lantern, whose released poses look unreliable")
    p.add_argument("--bootstrap", type=int, default=20000,
                   help="paired-scene bootstrap resamples for the delta CI (0 to skip)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, help="default <first results dir>/comparisons[_without_...].csv")
    p.set_defaults(func=compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
