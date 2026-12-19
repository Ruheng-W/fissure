"""Drop-in Scanpy-style AnnData interface for FISSURE (HDF5/h5ad-safe, zero hard scanpy/anndata dependency)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._core import Fissure
from ._knn import resolve_device


def _representation(adata: Any, use_rep: Optional[str]) -> dict:
    """Describe the matrix once; the same choice applies to future queries."""
    if use_rep is not None:
        return {"use_rep": use_rep}
    params = getattr(adata, "uns", {}).get("neighbors", {}).get("params", {})
    if params.get("layer") is not None:
        return {"layer": params["layer"]}
    rep = params.get("use_rep")
    n_pcs = params.get("n_pcs")
    if rep is None:
        rep = "X_pca" if n_pcs != 0 and "X_pca" in getattr(adata, "obsm", {}) else "X"
    source = {"use_rep": rep}
    if rep != "X" and n_pcs is not None:
        source["n_pcs"] = int(n_pcs)
    return source


def _extract_matrix(adata: Any, source: dict):
    if "layer" in source:
        return adata.layers[source["layer"]]
    rep = source["use_rep"]
    if rep == "X":
        return adata.X
    if rep not in getattr(adata, "obsm", {}):
        raise KeyError(f"Representation '{rep}' not found in adata.obsm.")
    x = adata.obsm[rep]
    if "n_pcs" not in source:
        return x
    n = source["n_pcs"]
    if not 0 < n <= x.shape[1]:
        raise ValueError(f"Cannot select the first {n} components of '{rep}' with {x.shape[1]} columns.")
    return x.iloc[:, :n] if hasattr(x, "iloc") else x[:, :n]


def _categorical(values, n):
    try:
        import pandas as pd
    except ImportError:
        return values.astype(str)
    return pd.Categorical.from_codes(values, categories=[str(i) for i in range(n)])


def fissure(
    adata: Any,
    *,
    use_rep: Optional[str] = None,
    key_added: str = "fissure",
    device: str = "auto",
    copy: bool = False,
) -> Optional[Any]:
    """
    Cluster an AnnData matrix without choosing a resolution.

    An explicit ``use_rep`` selects ``X`` or an ``obsm`` entry in full.
    Otherwise use the layer or embedding and component count recorded by
    Scanpy's neighbors, then ``X_pca`` or ``X``. Fit a new graph from the
    matrix; no Scanpy distances or connectivities enter the fit.

    Stores strictly HDF5/h5ad-serializable data:
      - ``adata.obs[key_added]``: categorical cluster labels (``"0"``, ``"1"``, ...)
      - ``adata.uns[key_added]``: dict containing ``params``, ``n_clusters``, ``linkage``, ``stats``,
        compact frozen reference arrays, and (when ``n_candidates > n_clusters``) the site-level sub-canonical merge tree needed for ``fissure.tl.predict()`` after ``write_h5ad()``.
    """
    target = adata.copy() if copy else adata
    source = _representation(target, use_rep)
    X = _extract_matrix(target, source)
    model = Fissure(device=device).fit(X)

    target.obs[key_added] = _categorical(model.labels_, model.n_clusters_)

    uns_payload = {
        "params": {"device": str(device), **source},
        "n_clusters": int(model.n_clusters_),
        "linkage": np.asarray(model.linkage_, dtype=np.float64),
        "stats": {str(k): int(v) for k, v in model.stats_.items()},
        "origin_ref": np.asarray(model._origin_, dtype=np.float64),
        "scale_ref": model._scale_,
        "mean_ref": np.asarray(model._mean_, dtype=np.float64),
        "labels_ref": np.asarray(model._labels_ref, dtype=np.int32),
        "rho_ref": np.asarray(model._rho_ref, dtype=np.float64),
        "tau2_ref": np.asarray(model._tau2_ref, dtype=np.float64),
        "k_ref": int(model._k_ref),
        "is_megascale": bool(model._is_megascale),
    }
    # Save the bounded reference itself, not a machine-dependent sort recipe.
    uns_payload["X_ref"] = np.asarray(model._X_ref, dtype=np.float64)
    uns_payload["counts_ref"] = model._counts_ref
    if model._candidate_joins is not None and len(model._candidate_joins):
        uns_payload["candidate_labels_ref"] = np.asarray(model._candidate_labels_ref, dtype=np.int32)
        uns_payload["candidate_joins"] = np.asarray(model._candidate_joins, dtype=np.int32)

    target.uns[key_added] = uns_payload
    return target if copy else None


def _legacy_order(X: np.ndarray) -> np.ndarray:
    """Read v0.4 references in the precise order used to serialize them.

    Isolated for backwards compatibility only. New fits never run this
    historical three-coordinate PCA (or its wide-table power iteration).
    """
    N, D = X.shape
    if N <= 1:
        return np.arange(N, dtype=np.int32)
    X64 = X.astype(np.float64, copy=False)
    mean = X64.mean(axis=0)
    Xc = X64 - mean[None, :]
    n_pcs = min(3, D)
    if D <= 128:
        cov = (Xc.T @ Xc) / float(max(N, 1))
        evals, evecs = np.linalg.eigh(cov)
        V = evecs[:, ::-1][:, :n_pcs].copy()
    else:
        V = np.zeros((D, n_pcs), dtype=np.float64)
        for j in range(n_pcs):
            v = np.cos(np.arange(1, D + 1, dtype=np.float64) * float(j + 1))
            for k in range(j):
                v -= np.dot(v, V[:, k]) * V[:, k]
            nv = float(np.linalg.norm(v))
            v = v / nv if nv > 1e-12 else np.eye(D, dtype=np.float64)[j]
            for _ in range(12):
                v = Xc.T @ (Xc @ v)
                for k in range(j):
                    v -= np.dot(v, V[:, k]) * V[:, k]
                nv = float(np.linalg.norm(v))
                if nv <= 1e-15:
                    break
                v /= nv
            V[:, j] = v

    for j in range(n_pcs):
        col = V[:, j]
        if col[int(np.argmax(np.abs(col)))] < 0.0:
            V[:, j] = -col

    proj = Xc @ V
    # Deterministic lexicographic sort (primary = PC1, tie-breakers = PC2, PC3, norm^2)
    n2 = np.sum(Xc * Xc, axis=1)
    keys = [n2] + [proj[:, j] for j in range(n_pcs - 1, -1, -1)]
    return np.lexsort(tuple(keys)).astype(np.int32)


def _reconstruct_predictor(ref: Any, key_ref: str, device: str = "auto") -> Fissure:
    """Reconstruct a frozen Fissure predictor from an AnnData object (works after h5ad round-trip)."""
    if isinstance(ref, Fissure):
        return ref
    if not (hasattr(ref, "uns") and key_ref in ref.uns):
        raise ValueError("`ref` must be a fitted Fissure instance or an AnnData fitted with fissure.tl.fissure.")
    meta = ref.uns[key_ref]
    model = Fissure(device=device)
    model._device_resolved_ = resolve_device(device)
    model.n_clusters_ = int(meta["n_clusters"])
    model.linkage_ = np.asarray(meta["linkage"], dtype=np.float64)
    model.stats_ = {str(k): int(v) for k, v in meta["stats"].items()}
    model._mean_ = np.asarray(meta["mean_ref"], dtype=np.float64)
    model._origin_ = np.asarray(meta.get("origin_ref", np.zeros_like(model._mean_)))
    model._scale_ = float(meta.get("scale_ref", 1.0))
    model._labels_ref = np.asarray(meta["labels_ref"], dtype=np.int32)
    model._counts_ref = np.asarray(meta.get("counts_ref", np.ones(len(model._labels_ref))), dtype=np.int64)
    model._rho_ref = np.asarray(meta["rho_ref"], dtype=np.float64)
    model._tau2_ref = np.asarray(meta["tau2_ref"], dtype=np.float64)
    model._k_ref = int(meta["k_ref"])
    model._is_megascale = bool(meta["is_megascale"])
    if "candidate_labels_ref" in meta and "candidate_joins" in meta:
        model._candidate_labels_ref = np.asarray(meta["candidate_labels_ref"], dtype=np.int32)
        model._candidate_joins = np.asarray(meta["candidate_joins"], dtype=np.int32)
    if "X_ref" in meta:
        if len(ref.obs) != model.stats_.get("n_observations", len(ref.obs)):
            raise ValueError("Reference AnnData shape does not match fitted Fissure metadata; refit this subset.")
        model._X_ref = np.ascontiguousarray(meta["X_ref"], dtype=np.float64)
    else:
        X_raw = _extract_matrix(ref, meta["params"])
        if hasattr(X_raw, "toarray"):
            X_raw = X_raw.toarray()
        X_raw = np.asarray(X_raw, dtype=np.float64)
        if X_raw.shape[0] != len(model._labels_ref) or X_raw.shape[1] != model._mean_.shape[0]:
            raise ValueError(
                f"Reference AnnData shape {X_raw.shape} does not match fitted Fissure metadata "
                f"in uns[{key_ref!r}] ({len(model._labels_ref)}, {model._mean_.shape[0]}); "
                "pass the full fitted reference or refit this subset."
            )
        # v0.4.x saved neither the small reference nor the row order.
        X_c = (X_raw.astype(np.float32) - model._mean_).astype(np.float32)
        canon_ord = _legacy_order(X_c)
        model._X_ref = np.ascontiguousarray(X_c[canon_ord], dtype=np.float64)
    # The display column in obs can be renamed, relabelled or removed.
    # The stored assignments, not display strings, define the reference.
    return model


def predict(
    adata_new: Any,
    ref: Any,
    *,
    use_rep: Optional[str] = None,
    key_ref: str = "fissure",
    key_added: str = "fissure",
    n_clusters: Optional[int] = None,
    device: str = "auto",
    copy: bool = False,
) -> Optional[Any]:
    """
    Transfer labels from a fitted model or a saved AnnData reference.

    An AnnData reference fixes the query matrix and component count unless
    ``use_rep`` explicitly selects a different matrix in the same coordinates.

    Writes predicted labels to ``adata_new.obs[key_added]``, confidence (max normalized affinity) to
    ``adata_new.obs[f'{key_added}_confidence']``, and OOD novelty score to
    ``adata_new.obs[f'{key_added}_novelty']``.
    """
    target = adata_new.copy() if copy else adata_new
    model = _reconstruct_predictor(ref, key_ref=key_ref, device=device)

    if use_rep is None and not isinstance(ref, Fissure):
        source = ref.uns[key_ref]["params"]
    else:
        source = _representation(target, use_rep)
    X_new = _extract_matrix(target, source)
    pred, conf, novelty, n_cats = model._transfer_cut(X_new, n_clusters)
    target.obs[key_added] = _categorical(pred, n_cats)
    target.obs[f"{key_added}_confidence"] = conf.astype(np.float32)
    target.obs[f"{key_added}_novelty"] = novelty
    return target if copy else None
