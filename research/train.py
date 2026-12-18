"""Train the HSGen full-spectrum (A) or residual-spectrum (B) model."""

import argparse
import copy
import hashlib
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hsgen.network import ATTR_SIZES, N_FREQ, N_TIME, UNet

SEED = 31649


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _model_hash(model):
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class Cache:
    """Read only training rows. No held-out signals or patient records are needed."""

    def __init__(self, path: Path, arm: str, device: torch.device):
        self.device = device
        meta = _read(path / "meta.json")
        if meta.get("status", "complete") != "complete":
            raise ValueError("Cache preparation has not completed.")
        if tuple(meta["attr_sizes"]) != ATTR_SIZES:
            raise ValueError("The cache has incompatible label vocabularies.")
        self.mean = float(meta["mean"])
        self.scale = float(meta["scale"])
        if not (math.isfinite(self.mean) and math.isfinite(self.scale) and self.scale > 0):
            raise ValueError("Invalid training spectrum normalization.")
        self.rows = _read(path / "train_rows.json")
        n = len(self.rows)
        if not n:
            raise ValueError("The training cache is empty.")
        shapes = {
            "spectra": (n, N_FREQ, N_TIME),
            "phase": (n, N_TIME),
            "phase_progress": (n, N_TIME),
            "attrs": (n, len(ATTR_SIZES)),
            "hr": (n,),
        }
        self.arrays = {}
        for name, shape in shapes.items():
            values = np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if values.shape != shape:
                raise ValueError(f"{name}.npy must have shape {shape}.")
            self.arrays[name] = values
        attrs = self.arrays["attrs"]
        if attrs.dtype.kind not in "iu" or np.any(attrs < 0) or np.any(attrs >= ATTR_SIZES):
            raise ValueError("Invalid integer condition codes.")
        hr = self.arrays["hr"]
        if not np.all(np.isfinite(hr) & (hr > 0)):
            raise ValueError("Training heart rates must be positive and finite.")
        phases = self.arrays["phase"]
        if phases.dtype.kind not in "iu" or phases.min() < 0 or phases.max() > 3:
            raise ValueError("Phase codes must be integers between 0 and 3.")
        progress = self.arrays["phase_progress"]
        if not np.all((progress >= 0) & (progress <= 1)):
            raise ValueError("Within-phase progress must be in [0, 1].")
        self.table = None
        if arm == "B":
            prior = np.load(path / "prior.npy", allow_pickle=False)
            if prior.shape != (5, 4, N_FREQ, 8) or not np.isfinite(prior).all():
                raise ValueError("Expected a finite [5, 4, 97, 8] dB prior.")
            self.table = torch.as_tensor(prior, dtype=torch.float32, device=device)
            self.table = self.table.permute(0, 1, 3, 2)
            self.kernel = torch.tensor(
                [0.004433, 0.054006, 0.242036, 0.39905, 0.242036, 0.054006, 0.004433],
                device=device,
            ).view(1, 1, 1, 7)

    def _basis(self, site, phase, progress):
        # Interpolate eight phase-relative spectral prototypes. Smooth in time.
        index = (progress * 8 - 0.5).clamp(0, 7)
        left = index.long()
        frac = (index - left)[..., None]
        a = self.table[site, phase, left]
        b = self.table[site, phase, (left + 1).clamp(max=7)]
        prior = (a * (1 - frac) + b * frac).transpose(1, 2).unsqueeze(1)
        prior = F.conv2d(F.pad(prior, (3, 3, 0, 0), mode="replicate"), self.kernel)
        return (prior - self.mean) / self.scale

    def batch(self, indices):
        rows = {
            key: torch.from_numpy(values[indices]).to(self.device)
            for key, values in self.arrays.items()
        }
        target = ((rows["spectra"].float() - self.mean) / self.scale)[:, None]
        phase = rows["phase"].long()
        progress = rows["phase_progress"].float()
        ids = rows["attrs"].long()
        timing = torch.cat([F.one_hot(phase, 4).transpose(1, 2).float(), progress[:, None]], 1)
        maps = timing.unsqueeze(2).expand(-1, -1, N_FREQ, -1)
        if self.table is None:
            basis = torch.zeros_like(target)
        else:
            basis = self._basis(ids[:, :1], phase, progress)
        return target - basis, ids, rows["hr"].float(), torch.cat([maps, basis], 1)


def training_order(cache: Cache, batch: int, steps: int, seed: int) -> np.ndarray:
    """Balance presence and draw patient, recording, window hierarchically."""
    groups = {1: {}, 2: {}}
    for i, row in enumerate(cache.rows):
        label = int(cache.arrays["attrs"][i, 1])
        if label not in groups:
            raise ValueError("A training row is missing its presence label.")
        if row.get("index", i) != i:
            raise ValueError("Row indices do not match cache order.")
        patient, recording = str(row["patient_id"]), str(row["recording_id"])
        groups[label].setdefault(patient, {}).setdefault(recording, []).append(i)
    if not all(groups.values()):
        raise ValueError("Balanced sampling requires both absent and present recordings.")
    people = {k: sorted(v) for k, v in groups.items()}
    records = {k: {p: sorted(rec) for p, rec in v.items()} for k, v in groups.items()}
    rng = np.random.default_rng(seed + 1)
    order = np.empty((steps, batch), np.int32)
    for i in range(steps):
        for j in range(batch):
            label = 1 + (i * batch + j) % 2
            patients = people[label]
            pid = patients[rng.integers(len(patients))]
            visits = records[label][pid]
            recording = visits[rng.integers(len(visits))]
            windows = groups[label][pid][recording]
            order[i, j] = windows[rng.integers(len(windows))]
        rng.shuffle(order[i])
    return order


def train(args):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu.")
    torch.set_num_threads(1 if cuda else min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    cache = Cache(args.cache, args.arm, device)
    order = training_order(cache, args.batch, args.steps, args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose a new or empty output directory for each run.")
    np.save(out / "training_order.npy", order, allow_pickle=False)
    net = UNet().to(device=device, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, fused=cuda)
    scaler = torch.amp.GradScaler("cuda", init_scale=512.0, enabled=cuda)
    rng = torch.Generator(device=device).manual_seed(args.seed + 2)
    plan = dict(
        arm=args.arm, seed=args.seed, steps=args.steps, batch=args.batch, lr=args.lr,
        init_sha=_model_hash(net), order_sha=hashlib.sha256((out / "training_order.npy").read_bytes()).hexdigest(),
        device=str(device), torch=str(torch.__version__), numpy=np.__version__,
    )
    _write(out / "training_plan.json", plan)
    print(json.dumps(plan), flush=True)

    schedule_hash = hashlib.sha256()
    start = time.monotonic()
    losses = []
    for i, indices in enumerate(order):
        step = i + 1
        x0, labels, rates, condition = cache.batch(indices)
        t = torch.rand(len(x0), generator=rng, device=device).clamp(1e-4, 1 - 1e-4)
        noise = torch.randn(x0.shape, generator=rng, device=device)
        drop = torch.rand(len(x0), generator=rng, device=device) < 0.12
        labels[drop, 1:] = 0
        sample_check = torch.cat([t, noise[:, 0, ::16, ::32].reshape(-1), drop.float()])
        schedule_hash.update(sample_check.detach().cpu().numpy().tobytes())
        angle = t[:, None, None, None] * (math.pi / 2)
        alpha, sigma = angle.cos(), angle.sin()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = args.lr * min(1.0, step / 100)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda):
            prediction = net(alpha * x0 + sigma * noise, t, labels, rates, condition)
        loss = F.mse_loss(prediction.float(), alpha * noise - sigma * x0)
        if not loss.isfinite():
            raise RuntimeError(f"Nonfinite loss at update {step}.")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        scale_before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < scale_before:
            raise RuntimeError(f"Mixed precision overflow at update {step}.")
        with torch.no_grad():
            decay = min(0.995, (1 + i) / (10 + i))
            for avg, value in zip(ema.parameters(), net.parameters()):
                avg.lerp_(value, 1 - decay)
        losses.append(float(loss.detach()))
        if step == 1 or step % 50 == 0 or step == args.steps:
            progress = dict(
                step=step, mean_loss=float(np.mean(losses)), last_loss=losses[-1],
                grad=float(grad), scale=scaler.get_scale(), examples=step * args.batch,
                elapsed_s=round(time.monotonic() - start, 2),
            )
            print(json.dumps(progress), flush=True)
            _write(out / "progress.json", progress)
            losses.clear()
        if step in args.previews or step == args.steps:
            path = out / ("model.pt" if step == args.steps else f"preview_{step}.pt")
            _save(path, dict(state=ema.state_dict(), step=step, arm=args.arm))
            _write(path.with_suffix(".json"), dict(
                arm=args.arm, step=step, attr_sizes=ATTR_SIZES, mean=cache.mean, scale=cache.scale,
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ))
            if args.save_training_state:
                _save(out / f"training_state_{step}.pt", dict(
                    model=net.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                    scaler=scaler.state_dict(), noise_rng=rng.get_state(), step=step, training_plan=plan,
                ))
    _write(out / "pairing.json", dict(
        **plan, optimizer_updates=args.steps, examples=args.steps * args.batch,
        noise_sha=schedule_hash.hexdigest(), ema_sha=_model_hash(ema),
    ))


def smoke(args):
    """Run one CPU update on artificial tensor shapes. Discard these weights."""
    with tempfile.TemporaryDirectory(prefix="hsgen_smoke_") as folder:
        cache = Path(folder)
        rng = np.random.default_rng(SEED)
        _write(cache / "meta.json", dict(mean=-30.0, scale=12.0, attr_sizes=ATTR_SIZES))
        _write(cache / "train_rows.json", [dict(patient_id=i, recording_id=i) for i in (0, 1)])
        np.save(cache / "spectra.npy", rng.normal(-30, 12, (2, N_FREQ, N_TIME)).astype("float32"))
        np.save(cache / "phase.npy", rng.integers(0, 4, (2, N_TIME), dtype=np.uint8))
        np.save(cache / "phase_progress.npy", rng.random((2, N_TIME), dtype=np.float32))
        np.save(cache / "hr.npy", np.array([80, 95], dtype=np.float32))
        np.save(cache / "attrs.npy", np.array([[4, 1, 0, 0, 0], [3, 2, 1, 1, 1]], dtype=np.int64))
        np.save(cache / "prior.npy", rng.normal(-30, 3, (5, 4, N_FREQ, 8)).astype("float32"))
        args.cache, args.output = cache, cache / "trial"
        args.device, args.steps, args.batch = "cpu", 1, 2
        train(args)
        saved = torch.load(args.output / "model.pt", weights_only=True, map_location="cpu")
        UNet().load_state_dict(saved["state"], strict=True)
        print(f"CPU smoke test passed for arm {args.arm}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Training cache directory")
    parser.add_argument("--output", type=Path, help="New or empty run directory")
    parser.add_argument("--arm", default="A", choices=["A", "B"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--previews", type=int, nargs="*", default=[2000, 3000])
    parser.add_argument("--save-training-state", action="store_true")
    parser.add_argument("--smoke", action="store_true", help=smoke.__doc__)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1 or args.seed < 0 or not 0 < args.lr < math.inf:
        parser.error("Use positive steps, batch and learning rate, and a nonnegative seed.")
    if args.smoke:
        if args.cache or args.output:
            parser.error("--smoke uses a temporary artificial cache and output.")
        smoke(args)
    elif args.cache and args.output:
        train(args)
    else:
        parser.error("Provide --cache and --output, or use --smoke.")


if __name__ == "__main__":
    main()
