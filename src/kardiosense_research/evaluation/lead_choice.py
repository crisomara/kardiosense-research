"""The pre-registered lead-set rule: a paired bootstrap of the drop from 12 leads, per class.

The rule and the candidate lead sets live in `configs/lead_configurations_run4.json`
(`decision_rule` and `configurations`), so the choice is a data edit, not a code edit:

- Each deciding class is tested on the first source, in the order `decision_source` then
  `fallback_sources`, with at least `min_positives` known positives and known negatives.
- Per class, the records of that source are resampled `bootstrap_resamples` times; each resample
  scores every configuration on the same records and averages AUROC over the seeds.
- `absolute_minimums` (AFIB) apply to the point estimate.
- `max_drop_from_reference` (HYP, CD, MI): drop = AUROC(reference) - AUROC(candidate). A set fails
  a class when the lower 95 % bound of the drop exceeds the limit, passes when the upper bound is
  at or below it, and is undecided otherwise.
- Among shippable sets that pass every class, prefer the fewest regions, then the fewest leads,
  then the higher mean AUROC over the deciding classes on their test sources (`rule_macro_auroc`).

Inputs are the `scores_<label>_<source>.npz` files `evaluate` writes, one per seed and source.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def auroc_columns(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Rank AUROC for every column of `scores` (n, k) against binary `y` (n,); NaN if a class is absent."""
    pos = y.astype(bool)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return np.full(scores.shape[1], np.nan)
    ranks = rankdata(scores, axis=0)
    return (ranks[pos].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def load_paired_scores(results_dir: str | Path, sources: list[str]) -> dict[str, dict]:
    """The per-record scores in scores_<label>_<source>.npz, stacked over labels (seeds).

    Returns {source: {"labels", "config_names", "scores" (seeds, configurations, records, classes),
    "truths", "known", "class_labels"}}. Every label of a source must have scored the same records
    under the same configurations, which is what one evaluation pass produces.
    """
    out: dict[str, dict] = {}
    for source in sources:
        files = sorted(
            p
            for p in Path(results_dir).glob("scores_*.npz")
            if p.stem.endswith(f"_{source}") and p.stem[len("scores_") : -len(source) - 1]
        )
        if not files:
            continue
        stack, labels, first = [], [], None
        for path in files:
            z = np.load(path, allow_pickle=False)
            if first is None:
                first = z
            elif list(z["config_names"]) != list(first["config_names"]) or not np.array_equal(
                z["truths"], first["truths"]
            ):
                raise SystemExit(
                    f"{path.name}: configurations or records differ from {files[0].name}; "
                    "the seeds of one run must share one scoring pass"
                )
            stack.append(np.asarray(z["scores"], dtype=np.float32))
            labels.append(path.stem[len("scores_") : -len(source) - 1])
        out[source] = {
            "labels": labels,
            "config_names": [str(c) for c in first["config_names"]],
            "scores": np.stack(stack),
            "truths": np.asarray(first["truths"], dtype=np.float32),
            "known": np.asarray(first["known"]) > 0,
            "class_labels": [str(c) for c in first["class_labels"]],
        }
    return out


def _tested_on(paired, available, classes, min_positives):
    tested_on: dict[str, str | None] = {}
    for klass in classes:
        tested_on[klass] = None
        for source in available:
            d = paired[source]
            j = d["class_labels"].index(klass)
            rows = d["known"][:, j]
            y = d["truths"][rows, j] > 0.5
            if y.sum() >= min_positives and (~y).sum() >= min_positives:
                tested_on[klass] = source
                break
    return tested_on


def _bootstrap(paired, tested_on, config_names, n_boot, seed):
    stats: dict[str, dict] = {}
    for klass, source in tested_on.items():
        if source is None:
            continue
        d = paired[source]
        j = d["class_labels"].index(klass)
        rows = d["known"][:, j]
        y = d["truths"][rows, j] > 0.5
        # Configurations by name, so a source written in another order cannot credit one set with another's score.
        missing = [n for n in config_names if n not in d["config_names"]]
        if missing:
            raise SystemExit(f"{source} has no scores for {missing}")
        order_idx = [d["config_names"].index(n) for n in config_names]
        per_seed = d["scores"][:, order_idx][:, :, rows, j]  # (seeds, configs, records)
        point = np.nanmean([auroc_columns(y, s.T) for s in per_seed], axis=0)
        rng = np.random.default_rng([seed, j])
        boot = np.empty((n_boot, len(config_names)))
        for b in range(n_boot):
            idx = rng.integers(0, len(y), len(y))
            boot[b] = np.nanmean([auroc_columns(y[idx], s[:, idx].T) for s in per_seed], axis=0)
        stats[klass] = {
            "source": source,
            "point": point,
            "boot": boot,
            "n": int(len(y)),
            "n_pos": int(y.sum()),
        }
    return stats


def paired_choose(
    paired: dict[str, dict],
    order: list[str],
    rule: dict,
    entries: dict,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Apply the rule to the stacked scores; return every verdict and the recommended set (or None)."""
    reference = rule.get("reference", "12")
    minimums = rule.get("absolute_minimums", {})
    max_drops = rule.get("max_drop_from_reference", {})
    min_positives = int(rule.get("min_positives", 30))
    classes = list(minimums) + list(max_drops)
    available = [s for s in order if s in paired]
    if not available:
        raise SystemExit(f"no scores_*_<source>.npz for any of {order}")
    config_names = paired[available[0]]["config_names"]
    if reference not in config_names:
        raise SystemExit(
            f"reference configuration {reference!r} is not among the scored sets {config_names}"
        )
    ref = config_names.index(reference)
    tested_on = _tested_on(paired, available, classes, min_positives)
    stats = _bootstrap(paired, tested_on, config_names, n_boot, seed)

    verdicts = []
    for k, name in enumerate(config_names):
        entry = entries.get(name, {})
        leads = list(entry.get("leads", []))
        n_leads = len(leads)
        regions = entry.get("regions")
        n_regions = len(regions) if regions else n_leads
        per_class, failures, undecided, untestable = {}, [], [], []
        for klass, floor in minimums.items():
            if klass not in stats:
                untestable.append(klass)
                continue
            st = stats[klass]
            value = float(st["point"][k])
            lo, hi = (float(v) for v in np.nanpercentile(st["boot"][:, k], [2.5, 97.5]))
            verdict = "pass" if value >= floor else "fail"
            per_class[klass] = {
                "auroc": round(value, 4),
                "ci": [round(lo, 4), round(hi, 4)],
                "floor": floor,
                "source": st["source"],
                "verdict": verdict,
            }
            if verdict == "fail":
                failures.append(
                    f"{klass} {value:.3f} [{lo:.3f}, {hi:.3f}] < {floor:.2f} on {st['source']}"
                )
        for klass, allowed in max_drops.items():
            if klass not in stats:
                untestable.append(klass)
                continue
            st = stats[klass]
            drop = float(st["point"][ref] - st["point"][k])
            dboot = st["boot"][:, ref] - st["boot"][:, k]
            lo, hi = (float(v) for v in np.nanpercentile(dboot, [2.5, 97.5]))
            verdict = "fail" if lo > allowed else ("pass" if hi <= allowed else "undecided")
            per_class[klass] = {
                "auroc": round(float(st["point"][k]), 4),
                "reference_auroc": round(float(st["point"][ref]), 4),
                "drop": round(drop, 4),
                "drop_ci": [round(lo, 4), round(hi, 4)],
                "allowed": allowed,
                "source": st["source"],
                "verdict": verdict,
            }
            if verdict == "fail":
                failures.append(
                    f"{klass} drops {drop:.3f} [{lo:.3f}, {hi:.3f}] > {allowed:.2f} from {reference} on {st['source']}"
                )
            elif verdict == "undecided":
                undecided.append(
                    f"{klass} drop {drop:.3f} [{lo:.3f}, {hi:.3f}] straddles {allowed:.2f} on {st['source']}"
                )
        rule_classes = [c for c in classes if c in stats]
        rule_macro = (
            float(np.nanmean([stats[c]["point"][k] for c in rule_classes]))
            if rule_classes
            else float("nan")
        )
        verdicts.append(
            {
                "configuration": name,
                "leads": leads,
                "n_leads": n_leads,
                "regions": regions or [],
                "n_regions": n_regions,
                "shippable": bool(entry.get("shippable", False)),
                "passes": not failures and not undecided and not untestable,
                "failures": failures,
                "undecided": undecided,
                "untestable": untestable,
                "rule_macro_auroc": round(rule_macro, 4),
                "per_class": per_class,
            }
        )

    candidates = [v for v in verdicts if v["passes"] and v["shippable"]]
    if rule.get("prefer", "fewest_regions") == "fewest_leads":
        candidates.sort(key=lambda v: (v["n_leads"], v["n_regions"], -v["rule_macro_auroc"]))
    else:
        candidates.sort(key=lambda v: (v["n_regions"], v["n_leads"], -v["rule_macro_auroc"]))
    labels = paired[available[0]]["labels"]
    return {
        "method": "paired_bootstrap",
        "n_boot": n_boot,
        "labels": labels,
        "verdicts": verdicts,
        "tested_on": tested_on,
        "undecided_classes": sorted(k for k, s in tested_on.items() if s is None),
        "recommended": candidates[0] if candidates else None,
    }


def choose_leads(
    results_dir: str | Path,
    lead_config: dict,
    n_boot: int | None = None,
    decision_source: str | None = None,
) -> dict:
    """Load the scores under `results_dir` and apply the rule in `lead_config` (the parsed JSON file)."""
    rule = {k: v for k, v in lead_config["decision_rule"].items() if k != "_comment"}
    entries = lead_config["configurations"]
    source = decision_source or rule.get("decision_source", "georgia")
    order = [source] + [s for s in rule.get("fallback_sources", []) if s != source]
    paired = load_paired_scores(results_dir, order)
    resamples = n_boot or int(rule.get("bootstrap_resamples", 2000))
    result = paired_choose(paired, order, rule, entries, n_boot=resamples)
    result["rule"] = rule
    result["sources_in_order"] = order
    return result


def print_paired(result: dict, reference: str = "12") -> None:
    print(
        f"verdicts (paired bootstrap, {result['n_boot']} resamples, seeds {result['labels']}; "
        "shippable configurations and the reference):"
    )
    for v in sorted(result["verdicts"], key=lambda v: (-v["n_leads"], v["configuration"])):
        if not v["shippable"] and v["configuration"] != reference:
            continue
        status = "PASS" if v["passes"] else ("undecided" if not v["failures"] else "fail")
        print(
            f"  [{status:>9}] {v['configuration']:<16} {v['n_leads']:>2} leads, {v['n_regions']} regions  {','.join(v['leads'])}"
        )
        for klass, pc in v["per_class"].items():
            if "drop" in pc:
                print(
                    f"           {klass:<5} {pc['auroc']:.3f} (ref {pc['reference_auroc']:.3f}), drop {pc['drop']:+.3f} "
                    f"[{pc['drop_ci'][0]:+.3f}, {pc['drop_ci'][1]:+.3f}] vs {pc['allowed']:.2f} on {pc['source']}: {pc['verdict']}"
                )
            else:
                print(
                    f"           {klass:<5} {pc['auroc']:.3f} [{pc['ci'][0]:.3f}, {pc['ci'][1]:.3f}] vs floor "
                    f"{pc['floor']:.2f} on {pc['source']}: {pc['verdict']}"
                )
        for note in v["untestable"]:
            print(f"           ? {note}: no source can score it")
    recommended = result["recommended"]
    if result["undecided_classes"]:
        print(
            f"\nUNDECIDED: {result['undecided_classes']} cannot be tested on any listed source "
            f"(fewer than min_positives known positives or negatives)."
        )
    elif recommended is None:
        straddling = [
            v["configuration"]
            for v in result["verdicts"]
            if v.get("undecided") and not v["failures"] and v["shippable"]
        ]
        if straddling:
            print(
                f"\nNO CONFIGURATION PASSES OUTRIGHT; undecided (interval straddles the limit): {straddling}."
            )
        else:
            print(
                "\nNO CONFIGURATION PASSES. Use 12 leads, or change the rule before looking at the numbers."
            )
    else:
        regions = (
            f", regions {', '.join(recommended['regions'])}" if recommended.get("regions") else ""
        )
        print(
            f"\nRECOMMENDED: {recommended['configuration']} "
            f"({recommended['n_leads']} leads: {', '.join(recommended['leads'])}{regions})"
        )
        if len(result["labels"]) < 3:
            print("  Treat as provisional: fewer than 3 seeds.")
