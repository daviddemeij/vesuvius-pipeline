"""vc_reader.transforms.Normalize (z-score, float64 statistics, population std) in plain torch, for GPU tensors; same numbers as the CPU build."""
import torch


@torch.no_grad()
def norm_torch(x, mode, eps):
    x = x.detach(); out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    if mode not in ('zscore_nonzero', 'zscore'): raise NotImplementedError(f'ct_norm {mode}: needs the CUDA build of vc_reader')
    for b in range(x.shape[0]):
        for c in range(x.shape[1]):
            r = x[b, c].double(); sel = r != 0 if mode == 'zscore_nonzero' else torch.ones_like(r, dtype=torch.bool); n = int(sel.sum())
            if not n: continue
            m = r[sel].mean(); s = torch.clamp(torch.sqrt(((r[sel] - m) ** 2).mean()), min=eps); z = ((r - m) / s).float(); out[b, c] = torch.where(sel, z, torch.zeros_like(z)) if mode != 'zscore' else z
    return out
