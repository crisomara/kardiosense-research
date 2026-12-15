"""The whole run as one command, in order, each step resuming where it stopped.

ECG backbone: fetch, build-cache, check, train, evaluate, choose-leads.
Structured office model: nhanes-fetch, structured-fit.

Layout under `--data` (large, keep on a persistent volume):
  raw/      downloads (about 60 GB)          caches/   v3.1 caches (about 56 GB)
  nhanes/   NHANES and LMF files (185 MB)    scratch/  temporary spill files (up to 12 GB)
Layout under `--out`:
  checkpoints/  best and resume checkpoints   results/  histories, scores, tables, lead choice
  structured/   structured contract and manifest

Every step calls the same code as its own subcommand. A step that finds its output already there
skips that work, so rerunning the pipeline after an interruption continues from the last step.
`fetch` downloads only what the caches still to be built need, so once a cache exists its raw
files can be deleted and a rerun will not download them again.
"""

from __future__ import annotations

from pathlib import Path

# Exit code 1 from these steps is a finding, not a crash: `check` reports a count that differs
# from run 4, `choose-leads` reports that no lead set passed the rule.
INFORMATIONAL = {"check", "choose-leads"}


def steps(
    data: Path,
    out: Path,
    device: str,
    num_workers: int | None,
    skip_ecg: bool,
    skip_structured: bool,
    seeds: str | None = None,
    config: str | None = None,
    lead_config: str | None = None,
) -> list[list[str]]:
    raw, caches, scratch = data / "raw", data / "caches", data / "scratch"
    ckpts, results = out / "checkpoints", out / "results"
    run_cfg = ["--config", str(config)] if config else []
    lead_cfg = ["--lead-config", str(lead_config)] if lead_config else []
    training = ["--cache-dir", str(caches), "--checkpoints", str(ckpts), "--results", str(results)]
    training += ["--device", device, *run_cfg, *lead_cfg]
    if num_workers is not None:
        training += ["--num-workers", str(num_workers)]
    if seeds:
        training += ["--seeds", seeds]
    plan: list[list[str]] = []
    if not skip_ecg:
        plan += [
            ["fetch", "--raw-dir", str(raw), "--cache-dir", str(caches), *run_cfg],
            ["build-cache", "--raw-dir", str(raw), "--cache-dir", str(caches)]
            + ["--scratch-dir", str(scratch), *run_cfg],
            ["check", "--cache-dir", str(caches), *run_cfg, *lead_cfg],
            ["train", *training],
            ["evaluate", *training],
            ["choose-leads", "--results", str(results), *lead_cfg]
            + ["--write", str(results / "lead_choice.json")],
        ]
    if not skip_structured:
        nhanes = str(data / "nhanes")
        plan += [
            ["nhanes-fetch", "--data-dir", nhanes],
            ["structured-fit", "--data-dir", nhanes, "--out", str(out / "structured")],
        ]
    return plan


def run(
    data,
    out,
    device: str = "auto",
    num_workers: int | None = None,
    skip_ecg: bool = False,
    skip_structured: bool = False,
    strict: bool = False,
    seeds: str | None = None,
    config: str | None = None,
    lead_config: str | None = None,
) -> int:
    from kardiosense_research.cli import main

    findings = []
    plan = steps(
        Path(data),
        Path(out),
        device,
        num_workers,
        skip_ecg,
        skip_structured,
        seeds=seeds,
        config=config,
        lead_config=lead_config,
    )
    for argv in plan:
        print(f"\n=== kardiosense {' '.join(argv)}", flush=True)
        code = main(argv)
        if code == 0:
            continue
        if argv[0] in INFORMATIONAL and not (strict and argv[0] == "check"):
            findings.append(f"{argv[0]} exited {code}")
            continue
        print(f"pipeline stopped: {argv[0]} exited {code}")
        return code
    print("\npipeline finished" + (f"; findings: {findings}" if findings else ""))
    return 0
