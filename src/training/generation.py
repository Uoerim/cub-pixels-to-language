"""Task-agnostic training loop for the Milestone 2 generative tasks.

Template Method: ``GenerationTrainer.fit`` owns epochs, AMP, scheduling,
checkpointing and MLflow tracking (via the Milestone 1 ``ExperimentTracker``);
a task supplies a ``TaskAdapter`` with ``loss(model, batch)`` and
``validate(model, loader)``. Colorization and captioning differ only there.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from tqdm.auto import tqdm

from src.training.trainer import ExperimentTracker, resolve_device


class TaskAdapter:
    score_key = "val_loss"
    higher_is_better = False

    def loss(self, model, batch, device):
        raise NotImplementedError

    def validate(self, model, loader, device):
        raise NotImplementedError


class GenerationTrainer:
    def __init__(self, model, adapter, config, extra_state=None):
        self.config = dict(config)
        self.device = resolve_device(config.get("device", "auto"))
        self.model = model.to(self.device)
        self.adapter = adapter
        self.extra_state = extra_state or {}
        parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(parameters, lr=config.get("lr", 3e-4), weight_decay=config.get("weight_decay", 1e-4))
        self.epochs = int(config.get("epochs", 10))
        self.save_dir = Path(config.get("save_dir", "outputs/run"))
        self.checkpoint_dir = self.save_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.name = config.get("model_type", config.get("task"))
        self.tracker = ExperimentTracker(config, self.save_dir / "logs" / self.name)
        self.amp = self.device.type == "cuda" and config.get("amp", True)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.best = -math.inf if adapter.higher_is_better else math.inf

    def _improved(self, value):
        return value > self.best if self.adapter.higher_is_better else value < self.best

    def _save(self, epoch, is_best):
        state = {"epoch": epoch, "model_state_dict": self.model.state_dict(), "config": self.config,
                 "history": self.tracker.history, "best_score": self.best, "mlflow_run_id": self.tracker.run_id, **self.extra_state}
        for name in [f"latest_{self.name}.pth"] + ([f"best_{self.name}.pth"] if is_best else []):
            path = self.checkpoint_dir / name
            torch.save(state, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)

    def fit(self, train_loader, val_loader):
        steps = self.epochs * len(train_loader)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(self.optimizer, max_lr=self.config.get("lr", 3e-4), total_steps=steps, pct_start=0.1)
        self.tracker.start()
        status = "FAILED"
        try:
            for epoch in range(1, self.epochs + 1):
                started = time.time()
                self.model.train()
                total, count = 0.0, 0
                limit = self.config.get("max_train_batches")
                for index, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}", leave=False, disable=not self.config.get("progress", True))):
                    if limit and index >= limit:
                        break
                    self.optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, enabled=self.amp):
                        loss = self.adapter.loss(self.model, batch, self.device)
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite loss encountered.")
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.get("clip", 5.0))
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    scheduler.step()
                    size = len(batch[0])
                    total += loss.item() * size
                    count += size
                self.model.eval()
                with torch.no_grad():
                    val = self.adapter.validate(self.model, val_loader, self.device)
                row = {"epoch": epoch, "lr": scheduler.get_last_lr()[0], "train_loss": total / max(count, 1),
                       **{f"val_{key}": float(value) for key, value in val.items()}, "epoch_seconds": time.time() - started}
                self.tracker.log_epoch(row)
                score = row[self.adapter.score_key]
                is_best = self._improved(score)
                if is_best:
                    self.best = score
                self._save(epoch, is_best)
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
            refs = []
            for path in sorted(self.checkpoint_dir.glob(f"*_{self.name}.pth")):
                refs.append({"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            (self.tracker.log_dir / "checkpoints.json").write_text(json.dumps({"run_id": self.tracker.run_id, "checkpoints": refs}, indent=2), encoding="utf-8")
            from src.visualization.generation import save_generation_curves

            save_generation_curves(self.tracker.history, self.tracker.log_dir / "figures", self.name)
            self.tracker.log_artifacts()
            status = "FINISHED"
            return self.tracker.history
        finally:
            self.tracker.close(status)
