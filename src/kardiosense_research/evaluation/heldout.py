"""Score the best checkpoint of every seed on validation and on the held-out sources.

Nothing here feeds back into training: the held-out sources never pick a checkpoint, stop a run or
set a weight. Per seed (label) and source it writes, to the results folder:

- `outputs_<label>_<source>.npz`: 12-lead probabilities, float16 embeddings, labels, known mask;
- `scores_<label>_<source>.npz`: per-record probabilities under every named lead configuration
  (the input of the lead-set rule);
- `lead_configuration_table.csv` (every named set) and `heldout_by_source.csv` (12-lead rows).

A class with fewer than `min_positives` known positives or known negatives is written empty, never
as an AUROC. These files hold per-record values derived from the datasets: they are run outputs,
kept on the data volume, never committed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from kardiosense_research import config as cfg
from kardiosense_research.constants import CLASS_LABELS
from kardiosense_research.data.dataset import PooledCacheDataset, cache_path, lead_mask_for
from kardiosense_research.evaluation.metrics import (
    class_auroc_masked,
    collect_outputs,
    known_positive_counts,
    macro_auroc,
)
from kardiosense_research.training.checkpoints import load_checkpoint


def too_few(n_positive, n_known, min_positives=30):
    """True when a class has fewer than `min_positives` known positives or known negatives."""
    return n_positive < min_positives or (n_known - n_positive) < min_positives


@torch.no_grad()
def score_configurations(
    model,
    dataset,
    configurations,
    device,
    batch_size=256,
    num_workers=0,
    min_positives=30,
    keep_scores=(),
):
    """Score every lead configuration from one pass over the data.

    Each batch is read once and run under every lead mask. Returns the per-configuration summary and,
    for the configurations in `keep_scores`, the per-record scores.
    """
    model.eval()
    masks = {name: lead_mask_for(leads).to(device) for name, leads in configurations.items()}
    scores = {name: [] for name in configurations}
    truths, knowns = [], []
    for sig, mask, y, known, _ in DataLoader(
        dataset, batch_size=batch_size, num_workers=num_workers
    ):
        sig, mask = sig.to(device), mask.to(device)
        for name, keep in masks.items():
            logits, _ = model(sig * keep[None, :, None], mask * keep[None, :])
            scores[name].append(torch.sigmoid(logits).cpu().numpy())
        truths.append(y.numpy())
        knowns.append(known.numpy())
    y_true, known = np.concatenate(truths), np.concatenate(knowns)
    n_known = {c: int(known[:, i].sum()) for i, c in enumerate(CLASS_LABELS)}
    n_positive = known_positive_counts(y_true, known)
    out = {}
    for name in configurations:
        per_class = class_auroc_masked(y_true, np.concatenate(scores[name]), known)
        per_class = {
            c: (None if too_few(n_positive[c], n_known[c], min_positives) else v)
            for c, v in per_class.items()
        }
        out[name] = {
            "n": int(len(y_true)),
            "per_class_auroc": per_class,
            "macro_auroc": macro_auroc(per_class),
            "n_positive": n_positive,
            "n_known": n_known,
        }
    kept = [name for name in configurations if name in keep_scores]
    per_record = {
        "config_names": np.array(kept),
        "scores": (
            np.stack([np.concatenate(scores[name]) for name in kept]).astype(np.float16)
            if kept
            else np.zeros((0, len(y_true), len(CLASS_LABELS)), np.float16)
        ),
        "truths": y_true,
        "known": known,
    }
    return out, per_record


def table_row(label, source, configuration, leads, scored):
    row = {
        "label": label,
        "source": source,
        "configuration": configuration,
        "n_leads": len(leads),
        "leads": " ".join(leads),
        "macro_auroc": scored["macro_auroc"],
        "n": scored["n"],
    }
    row.update({f"auroc_{k}": v for k, v in scored["per_class_auroc"].items()})
    row.update({f"pos_{k}": v for k, v in scored["n_positive"].items()})
    return row


def evaluate_runs(plan, ckpt_dir, results_dir, cache_dir, device, labels, num_workers=0) -> dict:
    """Validation and held-out scoring for every label (seed) in `labels`; returns the written paths."""
    rc = plan.run_config
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    configurations = cfg.lead_configurations(plan.lead_config)
    flat, edge = rc["flat_lead_mask"], rc["edge_fix"]
    heldout = [s for s in rc["heldout_sources"] if cache_path(cache_dir, s).exists()]
    val_ds = PooledCacheDataset(plan.train_paths, plan.val_idx, flat_lead_mask=flat, edge_fix=edge)
    lead_rows, source_rows = [], []
    for label in labels:
        model, _ = load_checkpoint(Path(ckpt_dir, f"{label}.pt"), device=device)
        out = collect_outputs(
            model, DataLoader(val_ds, batch_size=rc["batch_size"], num_workers=num_workers), device
        )
        np.savez(
            results_dir / f"outputs_{label}_validation.npz",
            **out,
            source_names=np.array(plan.train_sources),
            class_labels=np.array(CLASS_LABELS),
        )
        _, per_record = score_configurations(
            model,
            val_ds,
            configurations,
            device,
            rc["eval_batch_size"],
            num_workers,
            rc["min_positives"],
            keep_scores=configurations,
        )
        np.savez(
            results_dir / f"scores_{label}_validation.npz",
            **per_record,
            class_labels=np.array(CLASS_LABELS),
        )
        for source in heldout:
            dataset = PooledCacheDataset(
                [cache_path(cache_dir, source)], flat_lead_mask=flat, edge_fix=edge
            )
            out = collect_outputs(
                model,
                DataLoader(dataset, batch_size=rc["batch_size"], num_workers=num_workers),
                device,
            )
            np.savez(
                results_dir / f"outputs_{label}_{source}.npz",
                **out,
                class_labels=np.array(CLASS_LABELS),
            )
            scored, per_record = score_configurations(
                model,
                dataset,
                configurations,
                device,
                rc["eval_batch_size"],
                num_workers,
                rc["min_positives"],
                keep_scores=configurations,
            )
            np.savez(
                results_dir / f"scores_{label}_{source}.npz",
                **per_record,
                class_labels=np.array(CLASS_LABELS),
            )
            for configuration, leads in configurations.items():
                row = table_row(label, source, configuration, leads, scored[configuration])
                lead_rows.append(row)
                if configuration == "12":
                    source_rows.append(row)
            print(
                f"{label} {source}: {len(configurations)} lead sets on {scored['12']['n']:,} records"
            )
    paths = {
        "lead_configuration_table": results_dir / "lead_configuration_table.csv",
        "heldout_by_source": results_dir / "heldout_by_source.csv",
    }
    pd.DataFrame(lead_rows).to_csv(paths["lead_configuration_table"], index=False)
    pd.DataFrame(source_rows).to_csv(paths["heldout_by_source"], index=False)
    return {"heldout_sources": heldout, **{k: str(v) for k, v in paths.items()}}


def interval_summary(
    results_dir, labels, sources, n_boot=200, min_positives=30, seed=0
) -> pd.DataFrame:
    """Per source and class: AUROC and AUPRC averaged over seeds, with a 95 % percentile bootstrap
    interval (each resample of records averages the seeds)."""
    rng = np.random.default_rng(seed)
    rows = []
    for source in sources:
        outs = []
        for label in labels:
            path = Path(results_dir, f"outputs_{label}_{source}.npz")
            if path.exists():
                with np.load(path) as z:
                    outs.append({k: z[k] for k in ("scores", "truths", "known")})
        if not outs:
            continue
        for j, klass in enumerate(CLASS_LABELS):
            known = outs[0]["known"][:, j] > 0
            if not known.any():
                continue
            y = outs[0]["truths"][known, j]
            n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
            row = {
                "source": source,
                "class": klass,
                "n": int(known.sum()),
                "positives": n_pos,
                "seeds": len(outs),
            }
            if n_pos < min_positives or n_neg < min_positives:
                rows.append({**row, "note": "too few to score"})
                continue
            S = np.stack([o["scores"][known, j] for o in outs])
            aurocs = [roc_auc_score(y, s) for s in S]
            auprcs = [average_precision_score(y, s) for s in S]
            boot_auroc, boot_auprc = [], []
            for _ in range(n_boot):
                i = rng.integers(0, len(y), len(y))
                if 0 < y[i].sum() < len(i):
                    boot_auroc.append(np.mean([roc_auc_score(y[i], s[i]) for s in S]))
                    boot_auprc.append(np.mean([average_precision_score(y[i], s[i]) for s in S]))
            lo, hi = np.percentile(boot_auroc, [2.5, 97.5]) if boot_auroc else (None, None)
            plo, phi = np.percentile(boot_auprc, [2.5, 97.5]) if boot_auprc else (None, None)
            rows.append(
                {
                    **row,
                    "auroc": float(np.mean(aurocs)),
                    "auroc_sd": float(np.std(aurocs)),
                    "auroc_ci_low": lo,
                    "auroc_ci_high": hi,
                    "auprc": float(np.mean(auprcs)),
                    "auprc_ci_low": plo,
                    "auprc_ci_high": phi,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(Path(results_dir, "metrics_summary.csv"), index=False)
    return table


def finished_labels(ckpt_dir, label_prefix, seeds) -> list[str]:
    labels = [f"{label_prefix}_seed{s}" for s in seeds]
    done = [lab for lab in labels if Path(ckpt_dir, f"{lab}.pt").exists()]
    missing = sorted(set(labels) - set(done))
    if missing:
        print(json.dumps({"no checkpoint for": missing}))
    return done
