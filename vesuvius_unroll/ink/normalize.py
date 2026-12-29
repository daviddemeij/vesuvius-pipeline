D, N = 21, 384
import torch
import torch.nn.functional as F
def normalize(x):
    # q[::23] percentiles, median and MAD agree with infer.normalise on uint8 slabs.
    n = x.shape[0]
    sample = x.reshape(n, -1)[:, ::23].contiguous()
    h = torch.zeros((n, 256), dtype=torch.float32, device=x.device)
    h.scatter_add_(1, sample.long(), torch.ones_like(sample, dtype=torch.float32))
    masked = h[:, 1:].sum(1) >= 64
    h[:, 0] = torch.where(masked, 0.0, h[:, 0])
    c = h.cumsum(1)
    count = c[:, -1:]

    def quantile(c, vals, qs):
        pos = (count - 1) * torch.as_tensor(qs, device=c.device, dtype=torch.float64)
        a, b = pos.floor(), pos.ceil()
        ix = torch.searchsorted(c, torch.cat([a, b], -1).float(), right=True).clamp(
            max=255
        )
        lo, hi = vals.gather(1, ix).chunk(2, dim=-1)
        return torch.lerp(lo, hi, (pos - a).float())

    v = torch.arange(256, device=x.device, dtype=torch.float32).expand(n, 256)
    lo, med, hi = quantile(c, v, [0.01, 0.5, 0.99]).split(1, dim=1)
    clipped = v.clamp(lo, hi)
    dev, ix = (clipped - med).abs().sort(1)
    mad = quantile(h.gather(1, ix).cumsum(1), dev, [0.5])
    mu = (h * clipped).sum(1, keepdim=True) / count
    sd = ((clipped - mu).square() * h).sum(1, keepdim=True) / count
    scale = torch.where(mad > 1e-6, 1.4826 * mad, sd.clamp(min=1.0).sqrt())
    lut = (clipped - med) / scale
    lut[:, 0] = torch.where(masked, 0.0, lut[:, 0])
    out = lut.gather(1, x.reshape(n, -1).long()).view(n, 1, D, N, N)
    return out


