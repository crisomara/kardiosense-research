"""Command line: `kardiosense <command> ...` (or `python -m kardiosense_research.cli <command> ...`).

ECG backbone
  fetch            download the public ECG datasets (about 60 GB, resumable)
  build-cache      build the v3.1 caches from the downloads (about 56 GB)
  check            deterministic checks of the training caches (counts, split, pos_weight, epoch length)
  train            train every seed of the run-4 recipe
  evaluate         score validation and the held-out caches under every lead configuration
  choose-leads     apply the pre-registered lead-set rule to the evaluate output
  verify-weights   load checkpoint files strictly and compare them with the frozen run-4 record
  predict          score one ECG record (WFDB, CSV or .npy)
Structured office model
  nhanes-fetch     download the NHANES and Linked Mortality files (about 185 MB)
  structured-fit   fit the model and write its contract and manifest
  structured-predict  score people from a JSON file with a contract
Other
  pipeline         every step above in order (what the Kubernetes Job runs)
  smoke            end-to-end run on synthetic data, CPU only, no download
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _run_config(args):
    from kardiosense_research import config as cfg

    run_config = cfg.load_run_config(args.config)
    if getattr(args, "seeds", None):
        run_config["seeds"] = [int(s) for s in args.seeds.split(",")]
    return run_config, cfg.load_lead_config(args.lead_config)


def _run4_caches(args) -> list[str]:
    from kardiosense_research import config as cfg

    if getattr(args, "caches", None):
        return args.caches.split(",")
    run_config = cfg.load_run_config(getattr(args, "config", None))
    return list(run_config["train_sources"]) + list(run_config["heldout_sources"])


def cmd_fetch(args) -> int:
    from kardiosense_research.data.fetch import fetch_all
    from kardiosense_research.data.sources import is_built, raw_sources_for

    if args.sources:
        names = args.sources.split(",")
    else:
        caches = _run4_caches(args)
        if args.cache_dir:  # a cache that is built needs no download
            caches = [c for c in caches if not is_built(args.cache_dir, c)]
        names = raw_sources_for(caches)
        if not names:
            print(f"every cache is built in {args.cache_dir}; nothing to fetch")
            return 0
    try:
        fetch_all(args.raw_dir, names)
    except RuntimeError as error:  # a download that did not finish; finished files are kept
        print(f"fetch stopped: {error}\nRun the same command again to continue.")
        return 1
    print(f"downloads are in {args.raw_dir}")
    return 0


def cmd_build_cache(args) -> int:
    from kardiosense_research.data.build_caches import build_caches

    try:
        built = build_caches(
            args.raw_dir, args.cache_dir, _run4_caches(args), scratch=args.scratch_dir
        )
    except FileNotFoundError as error:  # a raw folder or file that `fetch` has not written yet
        print(f"build-cache stopped: {error}")
        return 1
    print(f"{len(built)} caches in {args.cache_dir}; next: kardiosense check --cache-dir ...")
    return 0


def cmd_pipeline(args) -> int:
    from kardiosense_research.pipeline import run

    return run(
        args.data,
        args.out,
        device=args.device,
        num_workers=args.num_workers,
        skip_ecg=args.skip_ecg,
        skip_structured=args.skip_structured,
        strict=args.strict,
        seeds=args.seeds,
        config=args.config,
        lead_config=args.lead_config,
    )


def cmd_check(args) -> int:
    from kardiosense_research.training.checks import deterministic_checks, label_mask_check
    from kardiosense_research.training.train import prepare

    run_config, lead_config = _run_config(args)
    plan = prepare(args.cache_dir, run_config, lead_config)
    for line in label_mask_check(plan):
        print(line)
    checks = deterministic_checks(plan, args.cache_dir)
    for name, c in checks.items():
        print(
            f"[{'ok' if c['ok'] else 'DIFFERS'}] {name}: expected {c['expected']}, got {c['got']}"
        )
    if plan.missing:
        print(f"missing training caches: {plan.missing}")
    return 0 if all(c["ok"] for c in checks.values()) and not plan.missing else 1


def cmd_train(args) -> int:
    from kardiosense_research.training.checks import label_mask_check
    from kardiosense_research.training.train import (
        prepare,
        resolve_device,
        train_seeds,
        write_manifest,
    )

    device = resolve_device(args.device)
    run_config, lead_config = _run_config(args)
    plan = prepare(args.cache_dir, run_config, lead_config)
    if plan.missing:
        print(f"WARNING: training without missing caches {plan.missing}; the result is not run 4")
    for line in label_mask_check(plan):
        print(line)
    print(
        f"{len(plan.train_idx):,} train / {len(plan.val_idx):,} validation records; device {device}"
    )
    runs = train_seeds(plan, args.checkpoints, args.results, device, num_workers=args.num_workers)
    print(f"wrote {write_manifest(plan, runs, args.results, device)}")
    return 0


def cmd_evaluate(args) -> int:
    from kardiosense_research.evaluation.heldout import (
        evaluate_runs,
        finished_labels,
        interval_summary,
    )
    from kardiosense_research.training.train import prepare, resolve_device

    device = resolve_device(args.device)
    run_config, lead_config = _run_config(args)
    plan = prepare(args.cache_dir, run_config, lead_config)
    labels = finished_labels(args.checkpoints, run_config["label_prefix"], run_config["seeds"])
    if not labels:
        raise SystemExit(
            f"no checkpoint {run_config['label_prefix']}_seed<N>.pt in {args.checkpoints}"
        )
    num_workers = run_config["num_workers"] if args.num_workers is None else args.num_workers
    written = evaluate_runs(
        plan, args.checkpoints, args.results, args.cache_dir, device, labels, num_workers
    )
    table = interval_summary(
        args.results,
        labels,
        ["validation"] + written["heldout_sources"],
        n_boot=args.bootstrap,
        min_positives=run_config["min_positives"],
    )
    print(table.to_string(index=False))
    return 0


def cmd_choose_leads(args) -> int:
    from kardiosense_research import config as cfg
    from kardiosense_research.evaluation.lead_choice import choose_leads, print_paired

    lead_config = cfg.load_lead_config(args.lead_config)
    result = choose_leads(
        args.results, lead_config, n_boot=args.bootstrap, decision_source=args.source
    )
    print_paired(result, result["rule"].get("reference", "12"))
    if args.write:
        Path(args.write).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        print(f"wrote {args.write}")
    return 0 if result["recommended"] else 1


def cmd_verify_weights(args) -> int:
    from kardiosense_research.config import load_frozen_record
    from kardiosense_research.training.checkpoints import frozen_entry, load_checkpoint

    frozen, ok = load_frozen_record(), True
    for path in args.weights:
        entry = frozen_entry(path, frozen)
        model, blob = load_checkpoint(path)
        print(
            json.dumps(
                {
                    "file": Path(path).name,
                    "frozen_run4_seed": entry["label"] if entry else None,
                    "epoch": blob.get("epoch"),
                    "select_exclude": blob.get("select_exclude"),
                    "label_crosswalk_version": blob.get("label_crosswalk_version"),
                    "recipe_equals_frozen": blob.get("recipe") == frozen["recipe"],
                    "strict_load": "ok",
                }
            )
        )
        ok &= entry is not None or not args.require_frozen
    return 0 if ok else 1


def cmd_predict(args) -> int:
    from kardiosense_research.inference.ecg import (
        ECGPredictor,
        NotFrozenError,
        UnusableRecordError,
    )
    from kardiosense_research.inference.readers import read_record

    try:
        predictor = ECGPredictor(
            args.weights, require_frozen=args.require_frozen, device=args.device
        )
    except NotFrozenError as error:
        print(json.dumps({"weights": args.weights, "refused": str(error)}))
        return 1
    for c in predictor.checkpoints:
        if c["frozen_run4_seed"] is None:
            print(f"note: {c['file']} is not one of the frozen run-4 checkpoints", file=sys.stderr)
    record = read_record(
        args.record, fs=args.fs, leads=args.leads.split(",") if args.leads else None
    )
    try:
        result = predictor.predict(record, threshold=args.threshold, with_embedding=args.embedding)
    except UnusableRecordError as error:
        print(json.dumps({"record": record.source, "refused": str(error)}))
        return 2
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_nhanes_fetch(args) -> int:
    from kardiosense_research.data.nhanes import fetch

    warnings = fetch(args.data_dir)
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"NHANES and Linked Mortality files are in {args.data_dir}")
    return 0


def cmd_structured_fit(args) -> int:
    from kardiosense_research.data.nhanes import build_cohort
    from kardiosense_research.training.structured_contract import write_outputs
    from kardiosense_research.training.structured_fit import fit

    cohort, report = build_cohort(args.data_dir)
    print(f"cohort: {report['n_total']:,} rows")
    result = fit(cohort, n_trials=args.trials, seed=args.seed, C=args.C)
    contract, manifest = write_outputs(result, args.out)
    r = result["report"]
    print(
        json.dumps(
            {
                "training_frame": [r["label"]["n_training_frame"], r["label"]["n_training_events"]],
                "split": {k: r["split"][k] for k in ("train", "cal", "test")},
                "C": r["C"],
                "test_auroc": r["test"]["auroc"],
                "contract": str(contract),
                "manifest": str(manifest),
            },
            indent=1,
        )
    )
    return 0


def cmd_structured_predict(args) -> int:
    from kardiosense_research.inference.structured import score_file

    print(
        json.dumps(
            score_file(args.contract, args.input, args.peer_baseline, args.threshold), indent=1
        )
    )
    return 0


def cmd_smoke(args) -> int:
    from kardiosense_research.smoke import run

    run(args.workdir)
    return 0


def _common(p, cache=True, ckpt=False, results=False):
    if cache:
        p.add_argument(
            "--cache-dir",
            required=True,
            help="folder holding <source>.npz caches and their .json sidecars",
        )
    if ckpt:
        p.add_argument("--checkpoints", required=True, help="folder for <label>.pt checkpoints")
    if results:
        p.add_argument("--results", required=True, help="folder for histories, scores and tables")
    p.add_argument("--config", help="run configuration JSON (default: the packaged run-4 recipe)")
    p.add_argument(
        "--lead-config", help="lead configuration JSON (default: the packaged run-4 file)"
    )


def build_parser() -> argparse.ArgumentParser:
    from kardiosense_research import __version__

    parser = argparse.ArgumentParser(
        prog="kardiosense",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download the public ECG datasets")
    p.add_argument("--raw-dir", required=True, help="downloads go in <raw-dir>/<source>/")
    p.add_argument(
        "--sources",
        help="comma-separated raw sources (ptbxl, code15, challenge2021, ecg_arrhythmia, samitrop, "
        "cinc2017, code_test, sph); default: every source the run-4 caches need",
    )
    p.add_argument("--caches", help="comma-separated cache names whose sources to fetch")
    p.add_argument(
        "--cache-dir",
        help="skip the sources whose caches are already built in this folder, so the raw files "
        "of a built cache can be deleted",
    )
    p.add_argument("--config", help="run configuration JSON (default: the packaged run-4 recipe)")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("build-cache", help="build the v3.1 caches from the downloads")
    p.add_argument("--raw-dir", required=True, help="the folder `fetch` wrote")
    p.add_argument("--cache-dir", required=True, help="caches are written as <name>.npz + .json")
    p.add_argument(
        "--scratch-dir",
        help="local folder for spill files (up to 12 GB); default: KARDIOSENSE_CACHE_SPILL_DIR or "
        "the system temporary folder",
    )
    p.add_argument("--caches", help="comma-separated cache names (default: every run-4 cache)")
    p.add_argument("--config", help="run configuration JSON (default: the packaged run-4 recipe)")
    p.set_defaults(func=cmd_build_cache)

    p = sub.add_parser("pipeline", help="run every step in order, resuming")
    p.add_argument("--data", required=True, help="large data folder: raw/, caches/, nhanes/")
    p.add_argument("--out", required=True, help="outputs: checkpoints/, results/, structured/")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default 8)")
    p.add_argument("--seeds", help="comma-separated seeds (default 42,43,44)")
    p.add_argument("--skip-ecg", action="store_true", help="only the structured model")
    p.add_argument("--skip-structured", action="store_true", help="only the ECG backbone")
    p.add_argument(
        "--strict", action="store_true", help="stop when `check` finds a count that differs"
    )
    p.add_argument("--config", help="run configuration JSON (default: the packaged run-4 recipe)")
    p.add_argument(
        "--lead-config", help="lead configuration JSON (default: the packaged run-4 file)"
    )
    p.set_defaults(func=cmd_pipeline)

    p = sub.add_parser("check", help="deterministic checks of the training caches")
    _common(p)
    p.set_defaults(func=cmd_check)

    for name, func, help_text in (
        ("train", cmd_train, "train every seed"),
        ("evaluate", cmd_evaluate, "held-out scoring"),
    ):
        p = sub.add_parser(name, help=help_text)
        _common(p, ckpt=True, results=True)
        p.add_argument(
            "--device", default="auto", help="auto, cpu or cuda (cuda refuses to run without a GPU)"
        )
        p.add_argument(
            "--num-workers", type=int, default=None, help="DataLoader workers (default 8, as run 4)"
        )
        p.add_argument("--seeds", help="comma-separated seeds (default 42,43,44)")
        if name == "evaluate":
            p.add_argument(
                "--bootstrap", type=int, default=200, help="resamples for the interval summary"
            )
        p.set_defaults(func=func)

    p = sub.add_parser("choose-leads", help="apply the lead-set rule")
    p.add_argument("--results", required=True, help="the --results folder `evaluate` wrote")
    p.add_argument(
        "--lead-config", help="lead configuration JSON (default: the packaged run-4 file)"
    )
    p.add_argument("--bootstrap", type=int, help="resamples (default: the rule's 2000)")
    p.add_argument("--source", help="override the rule's decision source")
    p.add_argument("--write", help="also write the decision as JSON")
    p.set_defaults(func=cmd_choose_leads)

    p = sub.add_parser(
        "verify-weights",
        help="load checkpoints strictly and compare them with the frozen run-4 record",
        description="Prints one JSON line per file. For a checkpoint you trained, read strict_load "
        "and recipe_equals_frozen: a retrain is never bit-identical, so frozen_run4_seed is null. "
        "Exit 0 when every file loads strictly; with --require-frozen, exit 1 unless every file "
        "is one of the three frozen run-4 checkpoints (by SHA-256).",
    )
    p.add_argument("weights", nargs="+", help="checkpoint file(s) to check")
    p.add_argument(
        "--require-frozen",
        action="store_true",
        help="exit 1 unless every file is one of the frozen run-4 checkpoints",
    )
    p.set_defaults(func=cmd_verify_weights)

    p = sub.add_parser("predict", help="score one ECG record")
    p.add_argument("record", help="WFDB record path, .csv (header of lead names) or .npy")
    p.add_argument(
        "--weights", nargs="+", required=True, help="checkpoint file(s); several are averaged"
    )
    p.add_argument("--fs", type=float, help="sampling rate in Hz (required for CSV and .npy)")
    p.add_argument(
        "--leads",
        help="comma-separated lead names in channel order: required for .npy, and renames the "
        "channels of a WFDB or CSV record (for example --leads I for a one-lead strip named ECG)",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="probability at which a class is called (default 0.5, not a validated operating point)",
    )
    p.add_argument(
        "--require-frozen",
        action="store_true",
        help="refuse weights that are not a frozen run-4 checkpoint (exit 1, before loading)",
    )
    p.add_argument("--embedding", action="store_true", help="also return the 256-d embedding")
    p.add_argument("--device", default="cpu", help="cpu or cuda (default cpu)")
    p.add_argument("--out", help="also write the JSON result here")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("nhanes-fetch", help="download NHANES and Linked Mortality files")
    p.add_argument(
        "--data-dir", required=True, help="folder for the NHANES .XPT and mortality .dat files"
    )
    p.set_defaults(func=cmd_nhanes_fetch)

    p = sub.add_parser("structured-fit", help="fit the structured office model")
    p.add_argument("--data-dir", required=True, help="the folder nhanes-fetch wrote")
    p.add_argument(
        "--out", required=True, help="folder for structured_contract.json and the manifest"
    )
    p.add_argument("--trials", type=int, default=20, help="Optuna trials (default 20)")
    p.add_argument(
        "--seed", type=int, default=42, help="seed of the C search folds and sampler (default 42)"
    )
    p.add_argument("--C", type=float, default=None, help="skip the search and use this C")
    p.set_defaults(func=cmd_structured_fit)

    p = sub.add_parser(
        "structured-predict",
        help="score people with a structured contract",
        description="Inputs: age (years), sex (1 male, 0 female), systolic_bp and diastolic_bp (mmHg), "
        "bmi (kg/m^2), smoking_current, smoking_ever, diabetes (0/1); optional "
        "fasting_glucose in mmol/L (not mg/dL) and prior_cvd (0/1).",
    )
    p.add_argument(
        "--contract", required=True, help="structured_contract.json written by structured-fit"
    )
    p.add_argument("--input", required=True, help="JSON object or list of objects")
    p.add_argument(
        "--peer-baseline",
        help="JSON with intercept, age, age_sq_over_100, sex_male for another population",
    )
    p.add_argument(
        "--threshold", type=float, help="override the contract's refer probability threshold"
    )
    p.set_defaults(func=cmd_structured_predict)

    p = sub.add_parser("smoke", help="end-to-end run on synthetic data")
    p.add_argument("--workdir", help="keep the files here instead of a temporary folder")
    p.set_defaults(func=cmd_smoke)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
