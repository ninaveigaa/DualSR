"""Per-time evaluation of DualEDSR / DualHAT checkpoints on the JHTDB mixing HDF5.

For every snapshot time in the file, every checkpoint in each run directory
and a trilinear-interpolation baseline are evaluated on the same volumes.
Metrics (data are globally scaled to [0, 1] by build_mixing_dataset.py):

  MAE, RMSE        absolute errors, in normalized units
  nRMSE            RMSE divided by the std of the HR field at that time
  bias             mean(pred) - mean(HR)
  PSNR_fixed       PSNR with a fixed data range of 1 (comparable across times)
  PSNR_own         PSNR with each volume's own max-min range, as train.py's
                   compute_psnr does per batch (here per volume, then averaged)

Example (from the repo root, on a GPU node):
  python src/eval_per_time.py \
      --h5 data/jhtdb_mixing/mixing_density_hr64_cpv512.h5 \
      --run dualedsr:outputs/checkpoints/dualedsr_mixing_6265950 \
      --run dualhat:outputs/checkpoints/dualhat_mixing_6265951 \
      --out outputs/eval/per_time.csv
"""
import argparse
import csv
import glob
import math
import os
import sys

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from DualEDSR_arch import DualEDSR  # noqa: E402
from HATDualSR_arch import DualHAT  # noqa: E402


def build_model(kind):
    # same hyperparameters as slurm/arrhenius/run_dual*_mixing.sh
    if kind == "dualedsr":
        return DualEDSR(scale=4, base_filters=64, n_res_blocks=16,
                        in_channels=1, symmetric_z=False)
    if kind == "dualhat":
        return DualHAT(scale=4, in_channels=1, embed_dim=60, depths=(6, 6),
                       num_heads=(6, 6), window_size=8)
    raise ValueError(f"unknown model kind {kind!r} (use dualedsr or dualhat)")


class Acc:
    """Accumulates per-volume errors for one (method, time) pair."""

    def __init__(self):
        self.n = 0
        self.abs = 0.0      # sum of per-volume MAE
        self.mse = 0.0      # sum of per-volume MSE
        self.bias = 0.0     # sum of per-volume bias
        self.psnr_own = 0.0

    def add(self, pred, hr):
        # pred, hr: [B, 1, X, Y, Z] float tensors
        d = (pred - hr).flatten(1)
        mse = (d ** 2).mean(1)
        rng = (hr.flatten(1).max(1).values - hr.flatten(1).min(1).values).clamp_min(1e-8)
        self.n += d.shape[0]
        self.abs += d.abs().mean(1).sum().item()
        self.mse += mse.sum().item()
        self.bias += d.mean(1).sum().item()
        self.psnr_own += (20 * torch.log10(rng) - 10 * torch.log10(mse.clamp_min(1e-12))).sum().item()

    def row(self, hr_std):
        mse = self.mse / self.n
        rmse = math.sqrt(mse)
        return dict(n=self.n, MAE=self.abs / self.n, RMSE=rmse,
                    nRMSE=rmse / hr_std, bias=self.bias / self.n,
                    PSNR_fixed=-10 * math.log10(max(mse, 1e-12)),
                    PSNR_own=self.psnr_own / self.n)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5", required=True)
    p.add_argument("--run", action="append", default=[],
                   help="kind:checkpoint_dir (every model_iter*.pt inside is evaluated); repeatable")
    p.add_argument("--n_per_time", type=int, default=128,
                   help="volumes per snapshot time (the first N in the file)")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--out", default="outputs/eval/per_time.csv")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # methods: trilinear baseline + every checkpoint of every run
    methods = [("trilinear", None, None)]
    for spec in args.run:
        kind, ckdir = spec.split(":", 1)
        ckpts = sorted(glob.glob(os.path.join(ckdir, "model_iter*.pt")))
        if not ckpts:
            raise FileNotFoundError(f"no model_iter*.pt in {ckdir}")
        for ck in ckpts:
            name = f"{os.path.basename(os.path.normpath(ckdir))}@{os.path.basename(ck)[10:-3].lstrip('0')}"
            methods.append((name, kind, ck))
    print("methods:", ", ".join(m[0] for m in methods))

    with h5py.File(args.h5, "r") as f:
        t_all = f["t"][()]
        times = np.unique(t_all)
        # load the selected volumes once (64^3 HR float32: ~1 MB each)
        data = {}
        for t in times:
            idx = np.flatnonzero(np.isclose(t_all, t))[: args.n_per_time]
            lr = np.stack([f["lr"][i] for i in idx]).astype(np.float32)
            hr = np.stack([f["hr"][i] for i in idx]).astype(np.float32)
            data[float(t)] = (torch.from_numpy(lr).unsqueeze(1), torch.from_numpy(hr).unsqueeze(1))
            print(f"t={t:g}: {len(idx)} volumes, LR {lr.shape[1:]}, HR {hr.shape[1:]}, HR std {hr.std():.4f}")

    rows = []
    for name, kind, ck in methods:
        model = None
        if kind is not None:
            model = build_model(kind).to(device)
            model.load_state_dict(torch.load(ck, map_location=device))
            model.eval()
        for t, (lr_all, hr_all) in data.items():
            acc = Acc()
            with torch.no_grad():
                for s in range(0, lr_all.shape[0], args.batch_size):
                    lr = lr_all[s:s + args.batch_size].to(device)
                    hr = hr_all[s:s + args.batch_size].to(device)
                    if model is None:
                        pred = F.interpolate(lr, size=hr.shape[-3:], mode="trilinear", align_corners=False)
                    else:
                        pred = model(lr)[1]
                    acc.add(pred.float(), hr)
            r = acc.row(hr_std=float(hr_all.std()))
            rows.append(dict(method=name, t=t, **r))
            print(f"{name:40s} t={t:4g}  MAE={r['MAE']:.5f}  RMSE={r['RMSE']:.5f}  nRMSE={r['nRMSE']:.3f}  "
                  f"bias={r['bias']:+.5f}  PSNR_fixed={r['PSNR_fixed']:6.2f}  PSNR_own={r['PSNR_own']:6.2f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
