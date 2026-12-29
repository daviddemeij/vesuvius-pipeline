from pathlib import Path
from typing import Any
import torch
from .model import AtlasV9Model

def load_atlas_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    *,
    use_ema: bool = True,
    compile_model: bool = False,
    vit_attention_mode_override: str | None = None,
    ct_norm_override: str | None = None,
) -> tuple[AtlasV9Model, dict[str, Any]]:
    """Load any Atlas v9–v14 checkpoint (full or plane_axial_g2/g3) onto `device`."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    cfg = dict(ck.get("cfg", {}))
    attn_mode = (
        str(vit_attention_mode_override)
        if vit_attention_mode_override is not None
        else str(cfg.get("vit_attention_mode", "full"))
    )
    # Legacy checkpoints saved before `ct_norm` existed were trained with all-voxel z-score.
    ct_norm = (
        str(ct_norm_override)
        if ct_norm_override is not None
        else str(cfg.get("ct_norm", "zscore"))
    )
    if device.type=="cpu":
        from .cpu_model import AtlasV9Model as Network
    else:
        Network=AtlasV9Model
    model = Network(
        init_backbone="none",
        pooled_phasor_grid=int(cfg.get("pooled_phasor_grid", 0)),
        pooled_phasor_max_turns=float(cfg.get("pooled_phasor_max_turns", 0.55)),
        vit_attention_mode=attn_mode,
        decoder_96_only=bool(cfg.get("decoder_96_only", False)),
        ct_norm=ct_norm,
    ).to(device)

    raw_sd = ck.get("ema_model") if (use_ema and ck.get("ema_model")) else ck.get("model", ck)
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in raw_sd.items()}
    model.load_state_dict(sd, strict=True)
    if device.type == "cuda" and bool(cfg.get("channels_last_3d", True)):
        model.enable_channels_last_3d()
    model.eval()
    if compile_model and device.type == "cuda":
        model = torch.compile(model)
    meta = {
        "step": int(ck.get("step", -1)),
        "vit_attention_mode": attn_mode,
        "pooled_phasor_grid": int(cfg.get("pooled_phasor_grid", 0)),
        "side": int(cfg.get("side", 192)),
        "ct_norm": ct_norm,
    }
    return model, meta


