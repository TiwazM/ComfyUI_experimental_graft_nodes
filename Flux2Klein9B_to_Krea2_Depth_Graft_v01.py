"""
Experimental ComfyUI live graft node
FLUX.2 Klein 9B donor -> Krea 2 base
v0.1

Goal:
- pull some of the spatial layering / image-depth behavior of Flux into Krea 2
- patch only Krea attention projections (Q / K / V / optional out)
- leave Krea MLP blocks untouched

Architecture assumptions:
- FLUX.2 Klein 9B:
    hidden = 4096, heads = 32, head_dim = 128, single blocks = 24
    linear1 contains [Q, K, V, MLP...] in the first 12288 rows
    linear2 maps from combined attention/mlp stream, with the first 4096 input cols
    corresponding to the attention stream
- Krea 2:
    Q heads = 48, KV heads = 12, head_dim = 128, hidden = 6144, blocks = 28
    separate wq / wk / wv / wo matrices

This is intentionally experimental. Matching shapes is not the same as matching semantics.
"""

import copy
import hashlib
import re
from collections import OrderedDict

import torch
import torch.nn.functional as F


HEAD_DIM = 128

# FLUX.2 Klein 9B donor
FLUX_HEADS = 32
FLUX_HIDDEN = FLUX_HEADS * HEAD_DIM       # 4096
FLUX_SINGLE_LAYERS = 24
FLUX_QKV_ROWS = 3 * FLUX_HIDDEN           # 12288

# Krea 2 base
KREA_Q_HEADS = 48
KREA_KV_HEADS = 12
KREA_HIDDEN = KREA_Q_HEADS * HEAD_DIM     # 6144
KREA_LAYERS = 28

MAX_SAFE_SVD_NUMEL = 1_500_000


# -----------------------------------------------------------------------------
# model helpers
# -----------------------------------------------------------------------------

def _raw_state_dict(model):
    inner = getattr(model, "model", None)
    if inner is not None:
        dm = getattr(inner, "diffusion_model", None)
        if dm is not None and hasattr(dm, "state_dict"):
            return {f"diffusion_model.{k}": v for k, v in dm.state_dict().items()}
        if hasattr(inner, "state_dict"):
            return inner.state_dict()
    if hasattr(model, "model_state_dict"):
        return model.model_state_dict()
    raise ValueError("Could not obtain state_dict from MODEL input.")


def _cpu_clone_state_dict(model):
    out = {}
    for k, v in _raw_state_dict(model).items():
        if torch.is_tensor(v):
            out[k] = v.detach().cpu().clone()
    return out


def _clone_model(model):
    return model.clone() if hasattr(model, "clone") else copy.copy(model)


def _clear_existing_patches(out_model):
    for attr in ("patches", "object_patches", "object_patches_backup"):
        if hasattr(out_model, attr):
            try:
                cur = getattr(out_model, attr)
                if isinstance(cur, dict):
                    setattr(out_model, attr, {})
                elif isinstance(cur, list):
                    setattr(out_model, attr, [])
            except Exception:
                pass
    return out_model


# -----------------------------------------------------------------------------
# key helpers
# -----------------------------------------------------------------------------

def _strip_prefix(k):
    for p in ("model.diffusion_model.", "diffusion_model.", "model."):
        if k.startswith(p):
            return k[len(p):]
    return k


def _flux_single_index(k):
    kk = _strip_prefix(k)
    for pat in (
        r"(?:^|\.)single_blocks\.(\d+)\.",
        r"(?:^|\.)single_transformer_blocks\.(\d+)\.",
        r"(?:^|\.)single_stream_blocks\.(\d+)\.",
    ):
        m = re.search(pat, kk)
        if m:
            return int(m.group(1))
    return None


def _krea_block_index(k):
    kk = _strip_prefix(k)
    for pat in (
        r"(?:^|\.)(?:transformer_blocks|layers|blocks)\.(\d+)\.",
        r"(?:^|\.)joint_blocks\.(\d+)\.",
    ):
        m = re.search(pat, kk)
        if m:
            return int(m.group(1))
    return None


def _suffix_score(key, candidates):
    lk = key.lower()
    best = -1
    for i, c in enumerate(candidates):
        cl = c.lower()
        if lk.endswith(cl):
            best = max(best, 100 - i)
        elif cl in lk:
            best = max(best, 20 - i)
    return best


def _best_key(sd, block, index_fn, candidates):
    found = []
    for k, v in sd.items():
        if index_fn(k) != block:
            continue
        s = _suffix_score(_strip_prefix(k), candidates)
        if s >= 0:
            found.append((s, k))
    if not found:
        return None
    found.sort(reverse=True)
    return found[0][1]


FLUX_LINEAR1_NAMES = (
    "linear1.weight",
    "attn.to_qkv_mlp_proj.weight",
    "attention.to_qkv_mlp_proj.weight",
)
FLUX_LINEAR2_NAMES = (
    "linear2.weight",
    "attn.to_out.weight",
    "attention.to_out.weight",
)

KREA_Q_NAMES = (
    "attn.wq.weight",
    "attention.wq.weight",
    "attn.to_q.weight",
    "attention.to_q.weight",
    "attn.q_proj.weight",
    "attention.q_proj.weight",
)
KREA_K_NAMES = (
    "attn.wk.weight",
    "attention.wk.weight",
    "attn.to_k.weight",
    "attention.to_k.weight",
    "attn.k_proj.weight",
    "attention.k_proj.weight",
)
KREA_V_NAMES = (
    "attn.wv.weight",
    "attention.wv.weight",
    "attn.to_v.weight",
    "attention.to_v.weight",
    "attn.v_proj.weight",
    "attention.v_proj.weight",
)
KREA_OUT_NAMES = (
    "attn.wo.weight",
    "attention.wo.weight",
    "attn.to_out.0.weight",
    "attention.to_out.0.weight",
    "attn.out_proj.weight",
    "attention.out_proj.weight",
)


# -----------------------------------------------------------------------------
# math / projection helpers
# -----------------------------------------------------------------------------

def _orthogonal_component(base, donor, eps=1e-8):
    b = base.float()
    d = donor.float()
    denom = torch.sum(b * b).clamp_min(eps)
    coeff = torch.sum(d * b) / denom
    return d - coeff * b


def _match_norm(base, donor, eps=1e-8):
    b = base.float()
    d = donor.float()
    dn = torch.linalg.vector_norm(d).clamp_min(eps)
    bn = torch.linalg.vector_norm(b)
    return d * (bn / dn)


def _linear_mag(base, donor, strength, orthogonal=True, normalize_donor=True, eps=1e-8):
    orig_dtype = base.dtype
    b = base.float()
    d = donor.float()

    if normalize_donor:
        d = _match_norm(b, d, eps=eps)
    if orthogonal:
        d = _orthogonal_component(b, d, eps=eps)

    n = b + float(strength) * d
    n = n * (torch.linalg.vector_norm(b) / torch.linalg.vector_norm(n).clamp_min(eps))
    return n.to(orig_dtype)


def _delta(base, new):
    return new.to(dtype=base.dtype, device=base.device) - base


def _sig(t):
    x = t.detach().float().reshape(-1)[:4096].cpu().numpy().tobytes()
    return hashlib.sha1(x).hexdigest()[:10]


def _resize_1d_channels_first(x, out_len):
    return F.interpolate(
        x.unsqueeze(0),
        size=out_len,
        mode="linear",
        align_corners=False,
    ).squeeze(0)


def _resize_2d(x, out_rows, out_cols):
    return F.interpolate(
        x.float().unsqueeze(0).unsqueeze(0),
        size=(out_rows, out_cols),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)


def _canonicalize_svd_signs(u, vh):
    if u.numel() == 0:
        return u, vh
    idx = torch.argmax(torch.abs(u), dim=0)
    cols = torch.arange(u.shape[1], device=u.device)
    signs = torch.sign(u[idx, cols])
    signs[signs == 0] = 1.0
    u = u * signs.unsqueeze(0)
    vh = vh * signs.unsqueeze(1)
    return u, vh


def _svd_resize(mat, out_rows, out_cols, rank=128):
    m = mat.float()
    u, s, vh = torch.linalg.svd(m, full_matrices=False)
    r = int(min(rank, s.numel()))
    if r <= 0:
        return _resize_2d(m, out_rows, out_cols)

    u = u[:, :r]
    s = s[:r]
    vh = vh[:r, :]
    u, vh = _canonicalize_svd_signs(u, vh)

    if u.shape[0] != out_rows:
        u = _resize_1d_channels_first(u.T.contiguous(), out_rows).T.contiguous()
    if vh.shape[1] != out_cols:
        vh = _resize_1d_channels_first(vh.contiguous(), out_cols).contiguous()

    return (u * s.view(1, -1)) @ vh


def _project_matrix(mat, out_rows, out_cols, mode="svd", svd_rank=128):
    m = mat.float()

    if m.shape == (out_rows, out_cols):
        return m

    if mode == "truncate":
        if m.shape[0] < out_rows or m.shape[1] < out_cols:
            return _resize_2d(m, out_rows, out_cols)
        return m[:out_rows, :out_cols]

    if mode == "bilinear":
        return _resize_2d(m, out_rows, out_cols)

    if mode == "svd":
        if m.numel() > MAX_SAFE_SVD_NUMEL:
            return _resize_2d(m, out_rows, out_cols)
        return _svd_resize(m, out_rows, out_cols, rank=svd_rank)

    raise ValueError(f"Unknown projection mode: {mode}")


def _map_q_head(target_head, mode="proportional"):
    if mode == "repeat":
        return target_head % FLUX_HEADS

    # proportional spreads 32 donor heads over 48 target Q heads
    if KREA_Q_HEADS <= 1:
        return 0
    src = round(target_head * (FLUX_HEADS - 1) / (KREA_Q_HEADS - 1))
    return max(0, min(FLUX_HEADS - 1, int(src)))


def _map_kv_single_head(target_head, mode="proportional"):
    if mode == "repeat":
        return target_head % FLUX_HEADS

    if KREA_KV_HEADS <= 1:
        return 0
    src = round(target_head * (FLUX_HEADS - 1) / (KREA_KV_HEADS - 1))
    return max(0, min(FLUX_HEADS - 1, int(src)))


def _avg_flux_heads(head_mat, start_head, end_head):
    # head_mat shape = [FLUX_HIDDEN, FLUX_HIDDEN] for Q/K/V slices grouped by rows per head
    start_head = max(0, min(FLUX_HEADS, int(start_head)))
    end_head = max(start_head + 1, min(FLUX_HEADS, int(end_head)))
    parts = []
    for h in range(start_head, end_head):
        r0 = h * HEAD_DIM
        parts.append(head_mat[r0:r0 + HEAD_DIM, :].float())
    if len(parts) == 1:
        return parts[0]
    return torch.stack(parts, dim=0).mean(dim=0)


def _map_kv_average_group(target_head):
    # split 32 donor heads into 12 groups as evenly as possible
    start_h = round(target_head * FLUX_HEADS / KREA_KV_HEADS)
    end_h = round((target_head + 1) * FLUX_HEADS / KREA_KV_HEADS)
    end_h = max(start_h + 1, end_h)
    return start_h, end_h


# -----------------------------------------------------------------------------
# node
# -----------------------------------------------------------------------------

class Flux2Klein9BToKrea2DepthGraftV01:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "krea2_base": ("MODEL",),
            "flux2_klein_9b_donor": ("MODEL",),

            "krea_block_start": ("INT", {"default": 10, "min": 0, "max": KREA_LAYERS - 1}),
            "krea_block_end": ("INT", {"default": KREA_LAYERS, "min": 1, "max": KREA_LAYERS}),
            "flux_single_start": ("INT", {"default": 8, "min": 0, "max": FLUX_SINGLE_LAYERS - 1}),
            "flux_single_end": ("INT", {"default": FLUX_SINGLE_LAYERS, "min": 1, "max": FLUX_SINGLE_LAYERS}),

            "q_head_mapping": (["proportional", "repeat"], {"default": "proportional"}),
            "kv_head_mapping": (["average_groups", "proportional", "repeat"], {"default": "average_groups"}),

            "projection_mode": (["svd", "bilinear", "truncate"], {"default": "svd"}),
            "out_projection_mode": (["svd", "bilinear"], {"default": "svd"}),
            "svd_rank": ("INT", {"default": 128, "min": 4, "max": 256}),

            "q_strength": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 2.0, "step": 0.01}),
            "graft_kv": ("BOOLEAN", {"default": True}),
            "kv_strength": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 2.0, "step": 0.01}),

            "graft_out_proj": ("BOOLEAN", {"default": False}),
            "out_proj_strength": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 2.0, "step": 0.01}),

            "normalize_donor": ("BOOLEAN", {"default": True}),
            "orthogonal": ("BOOLEAN", {"default": True}),
            "compute_device": (["cpu", "cuda"], {"default": "cpu"}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "graft"
    CATEGORY = "model_merging/experimental"

    def graft(
        self,
        krea2_base,
        flux2_klein_9b_donor,
        krea_block_start,
        krea_block_end,
        flux_single_start,
        flux_single_end,
        q_head_mapping,
        kv_head_mapping,
        projection_mode,
        out_projection_mode,
        svd_rank,
        q_strength,
        graft_kv,
        kv_strength,
        graft_out_proj,
        out_proj_strength,
        normalize_donor,
        orthogonal,
        compute_device,
    ):
        if krea_block_end <= krea_block_start:
            raise ValueError("krea_block_end must be > krea_block_start")
        if flux_single_end <= flux_single_start:
            raise ValueError("flux_single_end must be > flux_single_start")

        dev = torch.device(
            "cuda" if compute_device == "cuda" and torch.cuda.is_available() else "cpu"
        )

        ksd = _cpu_clone_state_dict(krea2_base)
        fsd = _cpu_clone_state_dict(flux2_klein_9b_donor)

        out = _clear_existing_patches(_clone_model(krea2_base))
        if not hasattr(out, "add_patches"):
            raise ValueError("MODEL does not expose add_patches().")

        report = []
        patch_map = OrderedDict()
        patch_ops = 0

        detected_krea = sorted([k for k in ksd if _krea_block_index(k) is not None])
        if detected_krea:
            report.append("Detected Krea block key examples:")
            for k in detected_krea[:12]:
                report.append(f"  {k} {tuple(ksd[k].shape)}")
        else:
            report.append("WARNING: no Krea transformer-block keys detected.")

        detected_flux = sorted([k for k in fsd if _flux_single_index(k) is not None])
        if detected_flux:
            report.append("Detected Flux donor single key examples:")
            for k in detected_flux[:8]:
                report.append(f"  {k} {tuple(fsd[k].shape)}")
        else:
            report.append("WARNING: no Flux single-block keys detected.")

        kcount = krea_block_end - krea_block_start
        fcount = flux_single_end - flux_single_start

        for local_i, ki in enumerate(range(krea_block_start, krea_block_end)):
            fr = 0 if kcount == 1 else round(local_i * (fcount - 1) / max(kcount - 1, 1))
            fi = flux_single_start + fr

            qk = _best_key(ksd, ki, _krea_block_index, KREA_Q_NAMES)
            kk = _best_key(ksd, ki, _krea_block_index, KREA_K_NAMES)
            vk = _best_key(ksd, ki, _krea_block_index, KREA_V_NAMES)
            ok = _best_key(ksd, ki, _krea_block_index, KREA_OUT_NAMES)

            f1k = _best_key(fsd, fi, _flux_single_index, FLUX_LINEAR1_NAMES)
            f2k = _best_key(fsd, fi, _flux_single_index, FLUX_LINEAR2_NAMES)

            missing = []
            if qk is None:
                missing.append("Krea Q")
            if graft_kv and kk is None:
                missing.append("Krea K")
            if graft_kv and vk is None:
                missing.append("Krea V")
            if f1k is None:
                missing.append("Flux linear1")
            if graft_out_proj and ok is None:
                missing.append("Krea out")
            if graft_out_proj and f2k is None:
                missing.append("Flux linear2")
            if missing:
                report.append(f"krea {ki} <- flux {fi}: SKIP missing {', '.join(missing)}")
                continue

            bq = ksd[qk].to(dev)
            bk = ksd[kk].to(dev) if graft_kv else None
            bv = ksd[vk].to(dev) if graft_kv else None
            f1 = fsd[f1k].to(dev)

            if tuple(bq.shape) != (KREA_HIDDEN, KREA_HIDDEN):
                report.append(
                    f"krea {ki}: SKIP Krea Q shape={tuple(bq.shape)} expected={(KREA_HIDDEN, KREA_HIDDEN)} key={qk}"
                )
                continue
            if graft_kv:
                if tuple(bk.shape) != (KREA_KV_HEADS * HEAD_DIM, KREA_HIDDEN):
                    report.append(
                        f"krea {ki}: SKIP Krea K shape={tuple(bk.shape)} expected={(KREA_KV_HEADS * HEAD_DIM, KREA_HIDDEN)} key={kk}"
                    )
                    continue
                if tuple(bv.shape) != (KREA_KV_HEADS * HEAD_DIM, KREA_HIDDEN):
                    report.append(
                        f"krea {ki}: SKIP Krea V shape={tuple(bv.shape)} expected={(KREA_KV_HEADS * HEAD_DIM, KREA_HIDDEN)} key={vk}"
                    )
                    continue
            if f1.ndim != 2 or f1.shape[1] != FLUX_HIDDEN or f1.shape[0] < FLUX_QKV_ROWS:
                report.append(
                    f"krea {ki}: SKIP Flux linear1 shape={tuple(f1.shape)} key={f1k}"
                )
                continue

            donor_q_all = f1[0:FLUX_HIDDEN]
            donor_k_all = f1[FLUX_HIDDEN:2 * FLUX_HIDDEN]
            donor_v_all = f1[2 * FLUX_HIDDEN:3 * FLUX_HIDDEN]

            nbq = bq.clone()
            nbk = bk.clone() if graft_kv else None
            nbv = bv.clone() if graft_kv else None

            q_changes = 0
            kv_changes = 0

            # Q graft: 48 target heads from 32 donor heads
            if float(q_strength) != 0.0:
                for qh in range(KREA_Q_HEADS):
                    sh = _map_q_head(qh, q_head_mapping)
                    src = donor_q_all[sh * HEAD_DIM:(sh + 1) * HEAD_DIM, :]
                    src = _project_matrix(src, HEAD_DIM, KREA_HIDDEN, mode=projection_mode, svd_rank=svd_rank)

                    r0 = qh * HEAD_DIM
                    base = bq[r0:r0 + HEAD_DIM, :]
                    nbq[r0:r0 + HEAD_DIM, :] = _linear_mag(
                        base,
                        src,
                        q_strength,
                        orthogonal=orthogonal,
                        normalize_donor=normalize_donor,
                    )
                    q_changes += 1

            # K/V graft: 12 target KV heads from 32 donor heads
            if graft_kv and float(kv_strength) != 0.0:
                for kh in range(KREA_KV_HEADS):
                    if kv_head_mapping == "average_groups":
                        hs, he = _map_kv_average_group(kh)
                        src_k = _avg_flux_heads(donor_k_all, hs, he)
                        src_v = _avg_flux_heads(donor_v_all, hs, he)
                    else:
                        sh = _map_kv_single_head(kh, kv_head_mapping)
                        src_k = donor_k_all[sh * HEAD_DIM:(sh + 1) * HEAD_DIM, :].float()
                        src_v = donor_v_all[sh * HEAD_DIM:(sh + 1) * HEAD_DIM, :].float()

                    src_k = _project_matrix(src_k, HEAD_DIM, KREA_HIDDEN, mode=projection_mode, svd_rank=svd_rank)
                    src_v = _project_matrix(src_v, HEAD_DIM, KREA_HIDDEN, mode=projection_mode, svd_rank=svd_rank)

                    r0 = kh * HEAD_DIM
                    base_k = bk[r0:r0 + HEAD_DIM, :]
                    base_v = bv[r0:r0 + HEAD_DIM, :]
                    nbk[r0:r0 + HEAD_DIM, :] = _linear_mag(
                        base_k,
                        src_k,
                        kv_strength,
                        orthogonal=orthogonal,
                        normalize_donor=normalize_donor,
                    )
                    nbv[r0:r0 + HEAD_DIM, :] = _linear_mag(
                        base_v,
                        src_v,
                        kv_strength,
                        orthogonal=orthogonal,
                        normalize_donor=normalize_donor,
                    )
                    kv_changes += 2

            if q_changes:
                patch_map[qk] = (_delta(bq, nbq).cpu(),)
                patch_ops += 1
            if graft_kv and kv_changes:
                patch_map[kk] = (_delta(bk, nbk).cpu(),)
                patch_map[vk] = (_delta(bv, nbv).cpu(),)
                patch_ops += 2

            out_status = "off"
            if graft_out_proj and f2k is not None and ok is not None and float(out_proj_strength) != 0.0:
                bo = ksd[ok].to(dev)
                f2 = fsd[f2k].to(dev)
                # Flux linear2 shape is [4096, 16384]; first 4096 cols correspond to attention stream.
                if (
                    bo.ndim == 2
                    and tuple(bo.shape) == (KREA_HIDDEN, KREA_HIDDEN)
                    and f2.ndim == 2
                    and f2.shape[0] == FLUX_HIDDEN
                    and f2.shape[1] >= FLUX_HIDDEN
                ):
                    donor_o = f2[:, :FLUX_HIDDEN]
                    donor_o = _project_matrix(
                        donor_o,
                        KREA_HIDDEN,
                        KREA_HIDDEN,
                        mode=out_projection_mode,
                        svd_rank=svd_rank,
                    )
                    nbo = _linear_mag(
                        bo,
                        donor_o,
                        out_proj_strength,
                        orthogonal=orthogonal,
                        normalize_donor=normalize_donor,
                    )
                    patch_map[ok] = (_delta(bo, nbo).cpu(),)
                    patch_ops += 1
                    out_status = out_projection_mode
                else:
                    out_status = f"skip shape donor={tuple(f2.shape)} base={tuple(bo.shape)}"

            report.append(
                f"krea {ki} <- flux {fi}: PATCH "
                f"Q={q_changes} KV={kv_changes} "
                f"kq={qk} sig={_sig(bq)} "
                f"flux1={f1k} q_map={q_head_mapping} kv_map={kv_head_mapping}"
                + (f" flux2={f2k} out_mode={out_status}" if graft_out_proj else "")
            )

        if not patch_map:
            report.append("NO PATCHES APPLIED.")
        else:
            out.add_patches(patch_map, 1.0, 1.0)

        header = (
            "FLUX.2 Klein 9B -> Krea 2 Depth Graft v0.1 | "
            f"krea={krea_block_start}:{krea_block_end} "
            f"flux={flux_single_start}:{flux_single_end} "
            f"q_map={q_head_mapping} kv_map={kv_head_mapping} "
            f"proj={projection_mode} out_proj_mode={out_projection_mode} "
            f"svd_rank={svd_rank} "
            f"q={q_strength:.2f} "
            f"kv={'on' if graft_kv else 'off'}:{kv_strength:.2f} "
            f"out={'on' if graft_out_proj else 'off'}:{out_proj_strength:.2f} "
            f"normalize_donor={normalize_donor} orthogonal={orthogonal} "
            f"device={dev} patch_ops={patch_ops}"
        )

        full = header + "\n" + "\n".join(report)
        print(full)
        return out, full


NODE_CLASS_MAPPINGS = {
    "Flux2Klein9BToKrea2DepthGraftV01": Flux2Klein9BToKrea2DepthGraftV01,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Flux2Klein9BToKrea2DepthGraftV01": "🧪 FLUX.2 Klein 9B → Krea 2 Depth Graft v0.1",
}
