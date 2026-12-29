"""Gradient engine, readout fitting and batch evaluation."""

from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch import nn

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def valid_pairs(z, y, lengths, task):
    """Exclude right padding from both loss and metrics."""
    if task.sequence:
        steps = torch.arange(z.shape[1], device=z.device)
        valid = (steps < lengths[:, None]) & (steps >= task.washout)
        return z[valid], y[valid]
    return z, y


@torch.no_grad()
def infer(model, x, lengths, batch_size: int) -> torch.Tensor:
    """Predict on device in bounded batches."""
    if isinstance(model, nn.Module):
        model.eval()
    return torch.cat(
        [model(a, b) for a, b in zip(x.split(batch_size), lengths.split(batch_size), strict=True)]
    )


@torch.no_grad()
def evaluate(model, data: Batch, task, batch_size: int, metrics=None, loss=None):
    """Evaluate an entire partition without building a graph."""
    x, y, lengths = data
    z, y = valid_pairs(infer(model, x, lengths, batch_size), y, lengths, task)
    results = task.metrics(y.cpu().numpy(), z.cpu().numpy(), metrics) if metrics else {}
    if loss is not None:
        results["loss"] = float(loss(z, y))
    return results


def _optimizer(name, params, lr, decay, options):
    cls = getattr(torch.optim, name, None) if isinstance(name, str) else name
    if not isinstance(cls, type) or not issubclass(cls, torch.optim.Optimizer):
        raise ValueError(f"Unsupported gradient optimizer {name}")
    opts = dict(options or {})
    opts.setdefault("lr", lr)
    if decay:
        opts.setdefault("weight_decay", decay)
    if issubclass(cls, torch.optim.LBFGS) and "weight_decay" in opts:
        raise ValueError("LBFGS does not support weight decay")
    return cls(params, **opts)


def _scheduler(spec, opt):
    if callable(spec):
        return spec(opt)
    options = dict(spec)
    return getattr(torch.optim.lr_scheduler, options.pop("name"))(opt, **options)


def gradient(
    est,
    model: nn.Module,
    train: Batch,
    val: Batch | None,
    loss: Callable,
    epochs: int,
    *,
    stage="gradient",
    trial=False,
):
    """Fit a model or isolated candidate and account for all optimizer steps."""
    cfg = est.training_options or {}
    unknown = set(cfg) - {
        "optimizer_params",
        "amp",
        "accumulation",
        "clip_value",
        "clip_norm",
        "metrics",
        "shuffle",
        "min_delta",
        "restore_best",
    }
    if unknown:
        raise ValueError(f"Unknown training options: {sorted(unknown)}")
    for key in ("clip_norm", "clip_value", "min_delta"):
        if cfg.get(key) is not None and (not np.isfinite(cfg[key]) or cfg[key] < 0):
            raise ValueError(f"{key} must be finite and nonnegative")
    name = est.gradient_optimizer or (est.optimizer if est.family == "gradient" else None) or "Adam"
    params = [p for p in model.parameters() if p.requires_grad]
    opt = _optimizer(name, params, est.learning_rate, est.weight_decay, cfg.get("optimizer_params"))
    scheduler = _scheduler(est.scheduler, opt) if est.scheduler else None
    batch_schedule = isinstance(
        scheduler, (torch.optim.lr_scheduler.CyclicLR, torch.optim.lr_scheduler.OneCycleLR)
    )
    lbfgs = isinstance(opt, torch.optim.LBFGS)
    amp = cfg.get("amp", False)
    accumulation = cfg.get("accumulation", 1)
    device = train[0].device
    if lbfgs and (
        cfg.get("clip_value")
        or cfg.get("clip_norm")
        or any(isinstance(m, nn.Dropout) and m.p for m in model.modules())
    ):
        raise ValueError("LBFGS requires deterministic closures without dropout or clipping")
    if not isinstance(accumulation, (int, np.integer)) or accumulation < 1:
        raise ValueError("Accumulation must be a positive integer")
    if lbfgs and (amp or accumulation > 1 or est.weight_decay):
        raise ValueError("LBFGS requires full precision, no weight decay and single updates")
    if amp and device.type != "cuda":
        raise ValueError("Mixed precision currently requires CUDA")
    scaler = torch.amp.GradScaler("cuda", enabled=True) if amp else None
    best = float("inf")
    saved = None
    stale = 0
    n = len(train[0])
    metrics = cfg.get("metrics")
    sizes = train[2] - est.task_.washout if est.task_.sequence else None
    reduction = getattr(loss, "loss", loss)
    if isinstance(reduction, nn.CrossEntropyLoss) and reduction.weight is not None:
        sizes = reduction.weight[train[1]]
    denominator = sizes.sum() if sizes is not None else n
    if not trial:
        est.optimizer_ = opt
    for epoch in range(epochs):
        start = perf_counter()
        model.train()
        order = (
            torch.randperm(n, device=device)
            if cfg.get("shuffle", True)
            else torch.arange(n, device=device)
        )
        batches = order.split(est.batch_size)
        total = train[0].new_zeros(())
        lr = opt.param_groups[0]["lr"]
        for begin in range(0, len(batches), accumulation):
            group = batches[begin : begin + accumulation]
            count = sizes[torch.cat(group)].sum() if sizes is not None else sum(map(len, group))
            opt.zero_grad(set_to_none=True)
            for ids in group:
                x, y, lengths = (a[ids] for a in train)

                fraction = (sizes[ids].sum() if sizes is not None else len(ids)) / count

                def closure(x=x, y=y, lengths=lengths, weight=fraction):
                    if lbfgs:
                        opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type) if amp else nullcontext():
                        pred, target = valid_pairs(model(x, lengths), y, lengths, est.task_)
                        value = loss(pred, target) * weight
                    (scaler.scale(value) if scaler else value).backward()
                    est.n_samples_processed_ += len(x)
                    return value

                value = opt.step(closure) if lbfgs else closure()
                total += value.detach() * count
            if not lbfgs:
                if scaler:
                    scaler.unscale_(opt)
                if cfg.get("clip_value") is not None:
                    nn.utils.clip_grad_value_(params, cfg["clip_value"])
                if cfg.get("clip_norm") is not None:
                    nn.utils.clip_grad_norm_(params, cfg["clip_norm"])
                if scaler:
                    scale = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() < scale:
                        continue
                else:
                    opt.step()
            est.n_gradient_updates_ += 1
            if batch_schedule:
                scheduler.step()
        row = dict(stage=stage, epoch=epoch + 1, loss=float(total / denominator), learning_rate=lr)
        if not trial and metrics:
            row.update(evaluate(model, train, est.task_, est.batch_size, metrics))
        if val is not None and not trial:
            row.update(
                {
                    "val_" + k: v
                    for k, v in evaluate(
                        model, val, est.task_, est.batch_size, metrics, loss
                    ).items()
                }
            )
        monitor = row.get("val_loss", row["loss"])
        if not np.isfinite(monitor) or not np.isfinite(row["loss"]):
            raise FloatingPointError("Nonfinite training or validation loss")
        if scheduler and not batch_schedule:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(monitor)
            else:
                scheduler.step()
        if trial:
            continue
        if monitor < best - cfg.get("min_delta", 0):
            stale = 0
            best = monitor
            if cfg.get("restore_best", val is not None or est.patience is not None):
                saved = deepcopy(model.state_dict())
            if est.checkpoint:
                torch.save(model.state_dict(), est.checkpoint)
        else:
            stale += 1
        row.update(duration=perf_counter() - start, elapsed=perf_counter() - est._start)
        est.history_.append(row)
        if est.verbose:
            print(row)
        stop = any([cb(est, row) for cb in (est.callbacks or ())])
        if stop or (est.patience is not None and stale >= est.patience):
            break
    if saved is not None:
        model.load_state_dict(saved)
    model.eval()


@torch.no_grad()
def ridge(est, data: Batch) -> None:
    """Fit the affine ESN readout in CPU double precision with an unpenalized intercept."""
    model = est.model_.eval()
    if not isinstance(model.head, nn.Linear) or any(
        p.requires_grad and not n.startswith("head.") for n, p in model.named_parameters()
    ):
        raise ValueError("Ridge requires a fixed encoder and a linear head")
    x, y, lengths = data
    a, b = valid_pairs(model.features(x, lengths), y, lengths, est.task_)
    if est.task_.kind == "classification":
        b = (
            nn.functional.one_hot(b, num_classes=est.task_.width).float()
            if est.task_.width > 1
            else 2 * b - 1
        )
    elif est.task_.kind == "multilabel":
        b = 2 * b - 1
    a, b = (v.reshape(-1, v.shape[-1]).cpu().double() for v in (a, b))
    intercept = model.head.bias is not None
    if intercept:
        a = torch.cat([a, torch.ones_like(a[:, :1])], 1)
    reg = torch.eye(a.shape[1], dtype=a.dtype) * est.ridge_alpha
    if intercept:
        reg[-1, -1] = 0.0
    w = (
        torch.linalg.solve(a.T @ a + reg, a.T @ b)
        if est.ridge_alpha > 0
        else torch.linalg.lstsq(a, b).solution
    )
    if intercept:
        model.head.bias.copy_(w[-1])
        w = w[:-1]
    model.head.weight.copy_(w.T)
    est.n_samples_processed_ += len(x)
    est.history_.append({"stage": "ridge", "elapsed": perf_counter() - est._start})
