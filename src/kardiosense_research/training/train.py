"""Train the run-4 ECG backbone: one model per seed, the best epoch kept per seed.

Per seed: AdamW (lr 5e-4, weight decay 1e-4) with a OneCycle schedule stepped after every batch,
masked BCE with capped pos_weight, up to 25 epochs. Every epoch draws a fresh CODE-15 % subset
(at most 40 % of the epoch), validates at 12 leads, and keeps the checkpoint when the validation
macro AUPRC without CARDIOMYOPATHY improves; training stops after 5 epochs without improvement.
Held-out sources are never opened here.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from kardiosense_research import config as cfg
from kardiosense_research.constants import CLASS_LABELS
from kardiosense_research.data.dataset import (
    CappedShareSampler,
    EdgeBlank,
    LeadDropout,
    PooledCacheDataset,
    cache_path,
    source_family,
    split_indices,
)
from kardiosense_research.evaluation.metrics import evaluate
from kardiosense_research.models.ecg import KardioSenseECGModelV31, count_parameters
from kardiosense_research.training import checkpoints as ck
from kardiosense_research.training.loss import (
    masked_bce_with_logits,
    masked_loss_parts,
    positive_weights,
)


@dataclass
class TrainingPlan:
    """Everything one training run needs, built once by `prepare`."""

    run_config: dict
    lead_config: dict
    train_sources: list[str]
    train_paths: list[str]
    train_idx: list
    val_idx: list
    pos_weight: torch.Tensor
    recipe: dict
    missing: list[str] = field(default_factory=list)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda was asked for but no CUDA device is visible")
    return torch.device(name)


def prepare(cache_dir, run_config=None, lead_config=None, train_sources=None) -> TrainingPlan:
    """Resolve the training caches, split them, and compute pos_weight over the training split."""
    run_config = run_config or cfg.load_run_config()
    lead_config = lead_config or cfg.load_lead_config()
    wanted = list(train_sources or run_config["train_sources"])
    available = [s for s in wanted if cache_path(cache_dir, s).exists()]
    missing = [s for s in wanted if s not in available]
    if not available:
        raise SystemExit(f"no training cache found in {cache_dir} (looked for {wanted})")
    held = set(run_config["heldout_sources"])
    if held & set(available):
        raise SystemExit(f"held-out source(s) {sorted(held & set(available))} listed for training")
    paths = [str(cache_path(cache_dir, s)) for s in available]
    train_idx, val_idx = split_indices(
        paths, val_fraction=run_config["val_fraction"], seed=run_config["split_seed"]
    )
    Y, K = PooledCacheDataset(paths, train_idx).labels_and_known()
    pos_weight = positive_weights(
        torch.from_numpy(Y),
        torch.from_numpy(K),
        max_weight=run_config["max_pos_weight"],
        power=run_config["pos_weight_power"],
    )
    return TrainingPlan(
        run_config,
        lead_config,
        available,
        paths,
        train_idx,
        val_idx,
        pos_weight,
        cfg.recipe(run_config, lead_config, available),
        missing,
    )


def capped_mask(plan: TrainingPlan) -> np.ndarray:
    families = plan.run_config["capped_families"]
    return np.array(
        [
            any(source_family(plan.train_sources[s]) == f for f in families)
            for s, _ in plan.train_idx
        ]
    )


def train_one_run(
    model,
    plan: TrainingPlan,
    train_loader,
    val_loader,
    ckpt_dir,
    label,
    device,
    train_eval_loader=None,
    sampler=None,
):
    rc = plan.run_config
    epochs = int(rc["epochs"])
    model = model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=rc["lr"], weight_decay=rc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=rc["lr"], epochs=epochs, steps_per_epoch=max(len(train_loader), 1)
    )
    pos_weight = plan.pos_weight.to(device)
    select_exclude = rc["select_exclude"]
    n_sources, n_classes = len(plan.train_sources), len(CLASS_LABELS)
    history, best, stale, start_epoch, started = [], -1.0, 0, 0, time.time()
    checkpoint_path, last_path = Path(ckpt_dir, f"{label}.pt"), Path(ckpt_dir, f"{label}.last.pt")

    partial = ck.find_partial(ckpt_dir, label, plan.recipe)
    if partial is not None:
        state = torch.load(partial, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scheduler.load_state_dict(state["scheduler"])
        history, best, stale, start_epoch = (
            state["history"],
            state["best"],
            state["stale"],
            state["epoch"],
        )
        torch.set_rng_state(state["torch_rng"])
        print(f"[resume] {label}: continuing after epoch {start_epoch}")

    stopped_early = False
    for epoch in range(start_epoch, epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        running, batches, records = 0.0, 0, 0
        class_sum = torch.zeros(n_classes, device=device)
        class_n = torch.zeros(n_classes, device=device)
        source_sum = torch.zeros(n_sources, n_classes, device=device)
        source_n = torch.zeros(n_sources, n_classes, device=device)
        for sig, mask, y, known, source in train_loader:
            sig, mask, y, known = sig.to(device), mask.to(device), y.to(device), known.to(device)
            source = source.to(device).long()
            optimiser.zero_grad(set_to_none=True)
            logits, _ = model(sig, mask)
            loss = masked_bce_with_logits(logits, y, known, pos_weight=pos_weight)
            loss.backward()
            optimiser.step()
            scheduler.step()
            running += float(loss.detach().cpu())
            batches += 1
            records += len(y)
            with torch.no_grad():
                terms = masked_loss_parts(logits.detach(), y, known, pos_weight)
                class_sum += terms.sum(0)
                class_n += known.sum(0)
                source_sum.index_add_(0, source, terms)
                source_n.index_add_(0, source, known)

        scored = evaluate(model, val_loader, device, select_exclude=select_exclude)
        train_scored = (
            evaluate(model, train_eval_loader, device, select_exclude=select_exclude)
            if train_eval_loader is not None
            else None
        )
        train_select = train_scored["select_auprc"] if train_scored else None
        val_select = scored["select_auprc"]
        gap = (
            (train_select - val_select)
            if (train_select is not None and val_select is not None)
            else None
        )
        per_source_loss = (source_sum / source_n.clamp(min=1)).cpu().numpy()
        entry = {
            "epoch": epoch + 1,
            "train_loss": running / max(batches, 1),
            "epoch_records": records,
            "train_loss_by_class": dict(
                zip(CLASS_LABELS, (class_sum / class_n.clamp(min=1)).cpu().tolist(), strict=True)
            ),
            "train_loss_by_source": {
                plan.train_sources[s]: dict(
                    zip(CLASS_LABELS, per_source_loss[s].round(4).tolist(), strict=True)
                )
                for s in range(n_sources)
                if float(source_n[s].sum()) > 0
            },
            "val_macro_auroc": scored["macro_auroc"],
            "val_select_auroc": scored["select_auroc"],
            "val_macro_auprc": scored["macro_auprc"],
            "val_select_auprc": val_select,
            "val_per_class_auroc": scored["per_class_auroc"],
            "val_per_class_auprc": scored["per_class_auprc"],
            "val_n_positive": scored["n_positive"],
            "val_auroc_by_source": {
                plan.train_sources[s]: {c: v for c, v in per.items() if c in ("NORM", "AFIB")}
                for s, per in scored["by_source"].items()
            },
            "train_select_auprc": train_select,
            "train_val_gap_auprc": gap,
            "seconds": round(time.time() - started, 1),
        }
        history.append(entry)
        print(
            f"epoch {epoch + 1}/{epochs}: {records:,} records, loss {entry['train_loss']:.4f}, "
            f"val AUPRC (selection) {val_select}, val macro AUROC {entry['val_macro_auroc']}, train-val gap {gap}"
        )

        if val_select is not None and val_select > best:
            best, stale = val_select, 0
            ck.save_checkpoint(
                model,
                checkpoint_path,
                label,
                epoch + 1,
                entry["val_macro_auroc"],
                plan.recipe,
                select_exclude,
                history,
                val_select,
            )
        else:
            stale += 1

        tmp = Path(ckpt_dir, f"{label}.last.pt.tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "best": best,
                "stale": stale,
                "epoch": epoch + 1,
                "torch_rng": torch.get_rng_state(),
                "recipe": plan.recipe,
            },
            tmp,
        )
        os.replace(tmp, last_path)
        if stale >= rc["patience"]:
            print(f"early stop: no improvement in selection AUPRC for {rc['patience']} epochs")
            stopped_early = True
            break

    if not checkpoint_path.exists():  # no epoch produced a usable selection metric
        ck.save_checkpoint(
            model,
            checkpoint_path,
            label,
            len(history),
            history[-1]["val_macro_auroc"],
            plan.recipe,
            select_exclude,
            history,
        )
    summary = {
        "label": label,
        "epochs_run": len(history),
        "best_val_select_auprc": best if best >= 0 else None,
        "stopped_early": stopped_early,
        "recipe": plan.recipe,
    }
    ck.complete_marker(ckpt_dir, label).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return {
        "history": history,
        "best_val_select_auprc": summary["best_val_select_auprc"],
        "stopped_early": stopped_early,
    }


def train_seeds(plan: TrainingPlan, ckpt_dir, results_dir, device, num_workers=None) -> dict:
    """Train every seed of the plan (finished seeds with the same recipe are skipped); returns {label: run info}.

    `num_workers` overrides the DataLoader worker count of the run config (8 reproduces run 4's
    augmentation draws; 0 loads in the main process).
    """
    rc = plan.run_config
    seeds = list(rc["seeds"])
    num_workers = rc["num_workers"] if num_workers is None else num_workers
    batch_size = rc["batch_size"]
    n_eval = rc["train_eval_records"]
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    configurations = cfg.lead_configurations(plan.lead_config)
    weights = cfg.configuration_weights(plan.lead_config)
    capped = capped_mask(plan)
    perm = np.random.default_rng(rc["train_eval_seed"]).permutation(len(plan.train_idx))[:n_eval]
    train_eval_idx = [plan.train_idx[j] for j in perm]

    runs = {}
    for seed in seeds:
        label = f"{rc['label_prefix']}_seed{seed}"
        existing = ck.resolve_checkpoint(ckpt_dir, label, plan.recipe)
        if existing is not None:
            print(f"[skip] {label}: finished with this recipe")
            runs[label] = {"checkpoint": existing.name, "resumed": True}
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        train_ds = PooledCacheDataset(
            plan.train_paths,
            plan.train_idx,
            LeadDropout(configurations, weights, seed=seed, random_share=rc["random_subset_share"]),
            edge_blank=EdgeBlank(p=rc["edge_blank_p"], max_s=rc["edge_blank_max_s"], seed=seed),
            flat_lead_mask=rc["flat_lead_mask"],
            edge_fix=rc["edge_fix"],
        )
        val_ds = PooledCacheDataset(
            plan.train_paths,
            plan.val_idx,
            flat_lead_mask=rc["flat_lead_mask"],
            edge_fix=rc["edge_fix"],
        )
        train_eval_ds = PooledCacheDataset(
            plan.train_paths,
            train_eval_idx,
            flat_lead_mask=rc["flat_lead_mask"],
            edge_fix=rc["edge_fix"],
        )
        sampler = CappedShareSampler(capped, rc["source_share_cap"], seed)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=num_workers)
        train_eval_loader = (
            DataLoader(train_eval_ds, batch_size=batch_size, num_workers=num_workers)
            if n_eval
            else None
        )
        model = KardioSenseECGModelV31(dropout=rc["dropout"])
        print(
            f"=== {label}: {count_parameters(model):,} parameters; {len(sampler):,} records per epoch "
            f"({sampler.n_capped:,} from {rc['capped_families']})"
        )
        started = time.time()
        result = train_one_run(
            model,
            plan,
            train_loader,
            val_loader,
            ckpt_dir,
            label,
            device,
            train_eval_loader=train_eval_loader,
            sampler=sampler,
        )
        Path(results_dir, f"history_{label}.json").write_text(
            json.dumps(result["history"], indent=1), encoding="utf-8"
        )
        runs[label] = {
            "checkpoint": f"{label}.pt",
            "resumed": False,
            "best_val_select_auprc": result["best_val_select_auprc"],
            "epochs_run": len(result["history"]),
            "stopped_early": result["stopped_early"],
            "minutes": round((time.time() - started) / 60, 1),
        }
        print(
            f"=== {label} done in {runs[label]['minutes']} min, best selection AUPRC {result['best_val_select_auprc']}"
        )
    return runs


def write_manifest(
    plan: TrainingPlan, runs: dict, results_dir, device, extra: dict | None = None
) -> Path:
    rc = plan.run_config
    manifest = {
        "architecture": "KardioSenseECGModelV31",
        "label_crosswalk_version": "v3.1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "class_labels": list(CLASS_LABELS),
        "train_sources": plan.train_sources,
        "missing_sources": plan.missing,
        "n_train": len(plan.train_idx),
        "n_val": len(plan.val_idx),
        "epochs": rc["epochs"],
        "batch_size": rc["batch_size"],
        "lr": rc["lr"],
        "weight_decay": rc["weight_decay"],
        "dropout": rc["dropout"],
        "val_fraction": rc["val_fraction"],
        "seeds": rc["seeds"],
        "run_tag": rc["run_tag"],
        "lead_configurations": {
            k: list(v) for k, v in cfg.lead_configurations(plan.lead_config).items()
        },
        "pos_weight": plan.pos_weight.tolist(),
        "recipe": plan.recipe,
        "selection": {
            "metric": "macro AUPRC on validation",
            "excluded_classes": rc["select_exclude"],
            "patience": rc["patience"],
            "held_out_used_for_selection": False,
        },
        "source_share_cap": {"families": rc["capped_families"], "cap": rc["source_share_cap"]},
        "cardiomyopathy": "label masked for every source: the head is never trained, scored or returned",
        "runs": runs,
        "device": str(device),
        "torch": torch.__version__,
        **(extra or {}),
    }
    path = Path(results_dir, "run_manifest.json")
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path
