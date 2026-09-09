"""ReMAP-PET inference interface.

Consolidated public entry points for the trained ReMAP-PET Stage-1 model
(MedicalNet 3D ResNet-50, layer4 partially tuned, PET<->SUVR contrastive
+ SUVR regression alignment; see train_pet_foundation.py).

Four directions:
    PET2emb    : 3D FDG-PET volume           -> 256-d L2-normalized embedding
    SUVR2emb   : 120-region SUVR profile     -> 256-d L2-normalized embedding
    emb2SUVR   : embedding                   -> 120-region SUVR prediction (regression head)
    emb2PET    : embedding                   -> nearest real PET retrieved from a gallery

The Stage-1 checkpoint contains an *encoder only*: there is no PET volume
decoder / reconstruction head in the architecture, so ``emb2PET`` performs
nearest-neighbour retrieval over a gallery of reference PET embeddings rather
than image synthesis.

Checkpoint weights are resolved in this order:
    1. environment variable ``REMAP_PET_CKPT``
    2. ``DEFAULT_WEIGHTS_PATH`` below (edit freely)
    3. a ``runs/foundation/stage1_best.pt`` mirror next to this repository
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------
# Paths (edit / override freely)
# --------------------------------------------------------------------------
# Trained ReMAP-PET weights: MedicalNet 3D ResNet-50 + layer4 partial tuning,
# contrastive_weight=0.2, regression_weight=1.0, 50 epochs, output 96^3
# (July rebuttal re-run; test SUVR MAE ~0.066).
DEFAULT_WEIGHTS_PATH = "/data/Albus/DAIDASEN/Brain/runs/foundation/stage1_best.pt"
# Same weights (local mirror, for reference):
#   C:\\Users\\31670\\Desktop\\TMP\\Brain_july_reMAP_weights\\stage1_best.pt
# June-2026 canonical run (paper README numbers):
#   /data/Albus/DesonDai-PET/runs/foundation/medicalnet_layer4_regalign_best.pt

# Reference SUVR CSV used to resolve the 120 region-name order when
# emb2SUVR(..., return_labels=True) is requested. Any training SUVR csv works
# (region order is identical across subjects).
DEFAULT_SUVR_REF = os.environ.get(
    "REMAP_PET_SUVR_REF",
    "/data/Albus/DAIDASEN/Brain/petfdg_suvr_csv/002S2010_M00_fdg_pet.csv",
)

# Optional default gallery for emb2PET: .npz with "embeddings" (N x 256) and
# optional "ids" / "pet_path", or a metadata split csv (see _embed_manifest).
DEFAULT_GALLERY = os.environ.get("REMAP_PET_GALLERY", "")

REGION_COUNT = 120          # AAL-style regions (Background excluded)
EMBED_DIM = 256
OUTPUT_SIZE = (96, 96, 96)  # model input volume size (trilinear resize)
L2_EPS = 1e-6

_MODEL: Optional[dict] = None  # cached {"model", "args", "device", "out_size"}


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
def _candidate_weights() -> list[Path]:
    candidates: list[Path] = []
    if os.environ.get("REMAP_PET_CKPT"):
        candidates.append(Path(os.environ["REMAP_PET_CKPT"]))
    candidates.append(Path(DEFAULT_WEIGHTS_PATH))
    candidates.append(Path(__file__).resolve().parent.parent / "runs" / "foundation" / "stage1_best.pt")
    return [p for p in candidates if p.exists()]


def _load_model(device: Optional[str] = None) -> dict:
    """Load the Stage-1 checkpoint once (cached). Returns {'model','args','device','out_size'}."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    from train_pet_foundation import MedicalNetResNet50, PETSUVRFoundationModel

    paths = _candidate_weights()
    if not paths:
        raise FileNotFoundError(
            "No ReMAP-PET checkpoint found. Set REMAP_PET_CKPT or edit "
            "DEFAULT_WEIGHTS_PATH in remap_interfaces.py."
        )
    ckpt = torch.load(paths[0], map_location="cpu", weights_only=False)
    args = ckpt.get("args") or {}
    out_size = tuple(args.get("output_size", OUTPUT_SIZE))
    if out_size and isinstance(out_size[0], (list, tuple)):  # defensive
        out_size = tuple(out_size[0])

    model = PETSUVRFoundationModel(
        pet_encoder=MedicalNetResNet50(),
        n_regions=int(args.get("n_regions", REGION_COUNT)),
        embed_dim=int(args.get("embed_dim", EMBED_DIM)),
        freeze_encoder=True,
    )
    # Checkpoint state dict is self-contained (encoder + projectors + head):
    # load strictly, no external MedicalNet file required at inference time.
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    _MODEL = {"model": model, "args": args, "device": dev, "out_size": out_size}
    return _MODEL


def _tensor(x, device: str) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------
def load_pet_volume(pet: Union[str, Path, np.ndarray]) -> np.ndarray:
    """Return a 3D float32 FDG-PET volume from a .nii/.nii.gz/.npy path or an array."""
    if isinstance(pet, (str, Path)):
        p = Path(pet)
        if p.suffix == ".npy":
            vol = np.load(p)
        else:  # nifti
            import nibabel as nib

            vol = np.asarray(nib.load(str(p)).get_fdata(), dtype=np.float32)
    else:
        vol = np.asarray(pet, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"PET volume must be 3D, got shape {vol.shape}")
    return vol


def load_suvr(suvr: Union[str, Path, np.ndarray, Iterable]) -> np.ndarray:
    """Return a 120-dim SUVR vector (Background excluded).

    Accepts a CSV path (columns ``label_name`` / ``mean_scalar``) or a raw
    120-value array in the same region order as the training CSVs.
    """
    if isinstance(suvr, (str, Path)):
        from pet_vlm_dataset import load_suvr_vector

        _, values = load_suvr_vector(Path(suvr), include_background=False)
        vec = np.asarray(values, dtype=np.float32)
    else:
        vec = np.asarray(list(suvr), dtype=np.float32)
    if vec.ndim != 1 or vec.shape[0] != REGION_COUNT:
        raise ValueError(f"SUVR vector must have {REGION_COUNT} values, got shape {vec.shape}")
    return vec


def _preprocess_pet(vol: np.ndarray, out_size: tuple[int, int, int]) -> torch.Tensor:
    """Percentile-clip normalize (0.5-99.5 -> [0,1]) then trilinear-resize to out_size."""
    from pet_vlm_dataset import normalize_pet, resize_volume

    norm = normalize_pet(vol)
    resized = resize_volume(norm, out_size)  # (1, D, H, W)
    return resized[None]                     # (1, 1, D, H, W)


# --------------------------------------------------------------------------
# The four interface functions
# --------------------------------------------------------------------------
def PET2emb(
    pet: Union[str, Path, np.ndarray],
    device: Optional[str] = None,
    model: Optional[dict] = None,
    normalize: bool = True,
) -> np.ndarray:
    """3D FDG-PET -> 256-d L2-normalized embedding.

    ``pet`` may be a .nii/.nii.gz/.npy path or a raw 3D array. The returned
    vector is the canonical PET embedding used by emb2PET / emb2SUVR.
    """
    handle = model or _load_model(device)
    mod, dev, out_size = handle["model"], handle["device"], handle["out_size"]
    img = _preprocess_pet(load_pet_volume(pet), out_size).to(dev)
    with torch.no_grad():
        feat = mod.pet_encoder(img)
        z = mod.pet_projector(feat)
        if normalize:
            z = F.normalize(z, p=2, dim=-1, eps=L2_EPS)
    return z.squeeze(0).cpu().numpy().astype(np.float32)


def SUVR2emb(
    suvr: Union[str, Path, np.ndarray, Iterable],
    device: Optional[str] = None,
    model: Optional[dict] = None,
    normalize: bool = True,
) -> np.ndarray:
    """120-region SUVR profile -> 256-d L2-normalized embedding.

    ``suvr`` may be a CSV path (label_name / mean_scalar) or a raw 120-value
    array in training region order.
    """
    handle = model or _load_model(device)
    mod, dev = handle["model"], handle["device"]
    vec = _tensor(load_suvr(suvr), dev).unsqueeze(0)
    with torch.no_grad():
        z = mod.suvr_encoder(vec)
        if normalize:
            z = F.normalize(z, p=2, dim=-1, eps=L2_EPS)
    return z.squeeze(0).cpu().numpy().astype(np.float32)


def emb2SUVR(
    emb: Union[np.ndarray, torch.Tensor],
    device: Optional[str] = None,
    model: Optional[dict] = None,
    return_labels: bool = False,
) -> np.ndarray:
    """Embedding -> predicted 120-region SUVR profile (regression head).

    The head was trained on L2-normalized PET embeddings, so the query is
    re-normalized internally. With ``return_labels=True`` a tuple
    (values, region_names) is returned; region names are read from
    DEFAULT_SUVR_REF / REMAP_PET_SUVR_REF.
    """
    handle = model or _load_model(device)
    mod, dev = handle["model"], handle["device"]
    q = _tensor(emb, dev)
    if q.ndim == 1:
        q = q.unsqueeze(0)
    q = F.normalize(q, p=2, dim=-1, eps=L2_EPS)
    with torch.no_grad():
        pred = mod.suvr_head(q)
    out = pred.squeeze(0).cpu().numpy().astype(np.float32)
    if return_labels:
        return out, _region_labels()
    return out


def PET2SUVR(
    pet: Union[str, Path, np.ndarray],
    device: Optional[str] = None,
    return_labels: bool = False,
) -> np.ndarray:
    """3D FDG-PET -> reconstructed 120-region SUVR distribution.

    Chains PET2emb -> emb2SUVR (the regression head). This is the model's
    trained decode direction: PET -> regional metabolic (SUVR) profile.
    With return_labels=True returns (suvr_values, region_names).
    """
    out = emb2SUVR(PET2emb(pet, device=device), device=device)
    if return_labels:
        return out, _region_labels()
    return out


def emb2PET(
    emb: Union[np.ndarray, torch.Tensor],
    gallery: Optional[Union[str, Path, np.ndarray, tuple]] = None,
    k: int = 1,
    device: Optional[str] = None,
) -> list[dict]:
    """Embedding -> k nearest real PET subject(s) from a gallery (cosine).

    The checkpoint has no PET decoder; this retrieves the most similar
    reference subjects instead of synthesizing a volume.

    ``gallery`` may be:
      * np.ndarray (N, 256)                       -> rank/similarity only
      * tuple (embs (N, 256), ids sequence)       -> ids echoed in results
      * str/Path .npz: keys "embeddings", optional "ids" / "pet_path"
      * str/Path .csv manifest                    -> subjects embedded here
      * None                                      -> DEFAULT_GALLERY if set
    """
    handle = _load_model(device)
    dev = handle["device"]
    G, meta = _resolve_gallery(gallery, handle)
    q = _tensor(emb, dev)
    q = F.normalize(q.view(-1), p=2, dim=0, eps=L2_EPS).unsqueeze(0)  # (1,256)
    Gt = torch.as_tensor(G, dtype=torch.float32, device=dev)          # (N,256)
    with torch.no_grad():
        sim = F.normalize(Gt, p=2, dim=-1, eps=L2_EPS) @ q.T          # (N,1)
    sim = sim.squeeze(1).cpu().numpy()
    order = np.argsort(-sim)[: int(k)]
    results = []
    for rank, idx in enumerate(order, start=1):
        item = {"rank": int(rank), "score": float(sim[idx]), "index": int(idx)}
        if meta is not None:
            item.update(meta[idx])
        results.append(item)
    return results


# --------------------------------------------------------------------------
# Region labels & gallery helpers
# --------------------------------------------------------------------------
def _region_labels(ref: Optional[Union[str, Path]] = None) -> list[str]:
    """120 region names in training order (Background excluded)."""
    from pet_vlm_dataset import load_suvr_vector

    p = Path(ref) if ref is not None else Path(DEFAULT_SUVR_REF)
    if not p.exists():
        raise FileNotFoundError(
            "Region labels need a reference SUVR csv. Set REMAP_PET_SUVR_REF "
            "or edit DEFAULT_SUVR_REF in remap_interfaces.py."
        )
    labels, _ = load_suvr_vector(p, include_background=False)
    return labels


def _resolve_gallery(gallery, handle: dict) -> tuple[np.ndarray, Optional[list]]:
    if gallery is None:
        gallery = DEFAULT_GALLERY
    if gallery is None or (isinstance(gallery, str) and not gallery):
        raise ValueError(
            "emb2PET needs a gallery of reference PET embeddings: np.ndarray "
            "(N,256), (embs, ids), .npz('embeddings'[, 'ids'|'pet_path']), or a "
            "manifest csv; or set REMAP_PET_GALLERY / DEFAULT_GALLERY."
        )
    if isinstance(gallery, (str, Path)):
        p = Path(gallery)
        if p.suffix.lower() == ".csv":
            return _embed_manifest(p, handle)
        data = np.load(p)
        embs = data["embeddings"] if "embeddings" in data else np.asarray(data)
        ids = data["ids"] if "ids" in data else None
        paths = data["pet_path"] if "pet_path" in data else None
        n = embs.shape[0]
        meta: list[dict] = [{} for _ in range(n)]
        if ids is not None:
            for i in range(n):
                meta[i]["id"] = str(ids[i])
        if paths is not None:
            for i in range(n):
                meta[i]["pet_path"] = str(paths[i])
        return np.asarray(embs, dtype=np.float32), meta
    if isinstance(gallery, tuple) and len(gallery) == 2:
        embs, ids = gallery
        meta = [{"id": str(i)} for i in ids]
        return np.asarray(embs, dtype=np.float32), meta
    embs = np.asarray(gallery, dtype=np.float32)
    if embs.ndim != 2 or embs.shape[1] != EMBED_DIM:
        raise ValueError(f"gallery must be (N, {EMBED_DIM}), got {embs.shape}")
    return embs, None


def _embed_manifest(manifest_csv: Path, handle: dict) -> tuple[np.ndarray, list[dict]]:
    """Embed every subject listed in a metadata split csv for use as gallery.

    ``pet_path`` column is preferred (PET2emb); otherwise ``suvr_csv_path``
    (SUVR2emb). Relative paths are resolved against ``root`` (default: the
    manifest's directory). Returns (embeddings (N,256), meta list).
    """
    import pandas as pd

    df = pd.read_csv(manifest_csv)
    root = Path(os.environ.get("REMAP_PET_DATA_ROOT", manifest_csv.parent))
    use_pet = "pet_path" in df.columns and df["pet_path"].notna().any()
    col = "pet_path" if use_pet else "suvr_csv_path"
    if col not in df.columns:
        raise ValueError("manifest needs a 'pet_path' or 'suvr_csv_path' column")

    embs, meta = [], []
    for i, row in df.iterrows():
        raw = str(row[col])
        if not raw:
            continue
        p = Path(raw)
        if not p.is_absolute():
            p = root / p
        try:
            e = PET2emb(p, model=handle) if use_pet else SUVR2emb(p, model=handle)
        except Exception:
            continue  # unreadable / unprocessable row
        embs.append(e)
        m: dict = {"id": str(row.get("subject_id", row.get("sample_id", i)))}
        m[col] = str(p)
        meta.append(m)
    if not embs:
        raise RuntimeError(f"No gallery subjects could be embedded from {manifest_csv}")
    return np.stack(embs).astype(np.float32), meta


# --------------------------------------------------------------------------
# Quick self-check: python remap_interfaces.py
# --------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    vol = rng.random((112, 128, 112), dtype=np.float32)
    suvr_vec = rng.uniform(0.4, 1.6, size=REGION_COUNT).astype(np.float32)

    e_pet = PET2emb(vol)
    e_suvr = SUVR2emb(suvr_vec)
    pred = emb2SUVR(e_pet)
    print(f"PET2emb  -> {e_pet.shape}  norm={np.linalg.norm(e_pet):.4f}")
    print(f"SUVR2emb -> {e_suvr.shape}  norm={np.linalg.norm(e_suvr):.4f}")
    print(f"emb2SUVR -> {pred.shape}  min={pred.min():.3f} max={pred.max():.3f}")

    gallery = np.vstack([e_pet, e_suvr])
    hits = emb2PET(e_pet, gallery=gallery, k=2)
    print(f"emb2PET  -> {hits}")
