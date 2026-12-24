"""Drop-in Scanpy-style AnnData interface for FISSURE (HDF5/h5ad-safe, zero hard scanpy/anndata dependency)."""

from __future__ import annotations

import numbers
import warnings
from typing import Any, Optional

import numpy as np

from . import _BACKEND, Fissure

if _BACKEND == "native":
    from ._native._device import resolve_device
else:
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


def _row_sums_if_integer_counts(mat):
    """Return per-cell library sizes only if ``mat`` is an in-memory integer count matrix.

    Operates chunk-wise without copying dense matrices into float64 and skips
    backed on-disk HDF5/Zarr datasets so large or backed AnnData files incur
    negligible memory overhead.
    """
    if hasattr(mat, "nnz") and hasattr(mat, "tocsr"):
        if mat.nnz == 0:
            return None, False
        data = mat.data
        if np.issubdtype(data.dtype, np.integer):
            if int(data.min()) < 0:
                return None, True
        elif np.issubdtype(data.dtype, np.floating):
            if not np.isfinite(data).all() or float(data.min()) < 0.0:
                return None, True
            if not np.array_equal(data, np.trunc(data)):
                return None, True
        else:
            return None, True
        vals = np.asarray(mat.sum(axis=1), dtype=np.float64).ravel()
    elif isinstance(mat, np.ndarray):
        if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
            return None, False
        is_int_dtype = np.issubdtype(mat.dtype, np.integer)
        if not (is_int_dtype or np.issubdtype(mat.dtype, np.floating)):
            return None, True
        n_rows = mat.shape[0]
        vals = np.empty(n_rows, dtype=np.float64)
        chunk = 4096
        for start in range(0, n_rows, chunk):
            sub = mat[start : min(n_rows, start + chunk)]
            if is_int_dtype:
                if int(sub.min()) < 0:
                    return None, True
            else:
                if not np.isfinite(sub).all() or float(sub.min()) < 0.0:
                    return None, True
                if not np.array_equal(sub, np.trunc(sub)):
                    return None, True
            vals[start : start + len(sub)] = sub.sum(axis=1, dtype=np.float64)
    else:
        # Backed HDF5/Zarr sparse or dense dataset: do not pull into RAM.
        return None, "backed"
    if np.allclose(vals, vals[0]):
        return None, False
    return vals, False


def _obs_numeric_counts(col, n_obs: int) -> Optional[np.ndarray]:
    """Extract a finite, non-negative, non-constant 1D float64 array from an obs column.

    Categorical columns (including numeric categories) are intentionally
    rejected because ``obs`` categoricals represent discrete group labels
    rather than continuous sequencing depth.
    """
    raw = col if hasattr(col, "dtype") else np.asarray(col)
    if raw.ndim != 1 or len(raw) != n_obs or n_obs == 0:
        return None
    dt = raw.dtype
    if dt.name == "category":
        return None
    if dt.kind in ("i", "u", "f"):
        vals = (
            np.asarray(raw, dtype=np.float64)
            if isinstance(dt, np.dtype)
            else raw.to_numpy(dtype=np.float64, na_value=np.nan)
        )
    elif dt.kind == "O":
        arr = raw.to_numpy(copy=False) if hasattr(raw, "to_numpy") else raw
        types = set(map(type, arr))
        if not all(issubclass(t, numbers.Real) and not issubclass(t, (bool, np.bool_)) for t in types):
            return None
        try:
            vals = np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return None
    else:
        return None
    if not np.isfinite(vals).all() or float(vals.min()) < 0.0:
        return None
    if np.allclose(vals, vals[0]):
        return None
    return vals


def _extract_library_sizes(adata):
    """Extract per-cell sequencing depth from integer counts or library-size obs columns.

    Diagnostic only; never alters fitted labels or linkage. Rejects non-integer
    floats in ``layers['counts']``, ``raw.X``, and ``adata.X``.
    """
    bad_counts_layer = False
    saw_backed = bool(getattr(adata, "isbacked", False))
    layers = getattr(adata, "layers", None)
    if layers is not None and "counts" in layers:
        vals, status = _row_sums_if_integer_counts(layers["counts"])
        if vals is not None:
            return vals, "layers['counts']", False, False
        if status == "backed":
            saw_backed = True
        elif status:
            bad_counts_layer = True

    obs = getattr(adata, "obs", None)
    if obs is not None:
        for col in ("total_counts", "n_counts", "nCount_RNA"):
            if col in obs:
                vals = _obs_numeric_counts(obs[col], adata.n_obs)
                if vals is not None:
                    return vals, f"obs[{col!r}]", False, False

    raw = getattr(adata, "raw", None)
    if raw is not None and getattr(raw, "X", None) is not None:
        vals, status = _row_sums_if_integer_counts(raw.X)
        if vals is not None:
            return vals, "raw.X", False, False
        if status == "backed":
            saw_backed = True

    x_mat = getattr(adata, "X", None)
    if x_mat is not None:
        vals, status = _row_sums_if_integer_counts(x_mat)
        if vals is not None:
            return vals, "X", False, False
        if status == "backed":
            saw_backed = True

    return None, None, bad_counts_layer, saw_backed


def _average_ranks(values):
    """Ranks from one; equal values share their mean rank."""
    _, place, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - 0.5 * (counts - 1))[place]


def _depth_association(model: Fissure, lib: np.ndarray, source: str) -> dict:
    """Measure continuous Spearman association between sequencing depth and every split."""
    log_lib = np.log1p(np.maximum(lib, 0.0))
    n = len(log_lib)
    labels = model.labels_
    k = model.n_clusters_
    if k <= 1 or n < 2:
        return {
            "source": str(source),
            "split_spearman_r": np.empty(0, dtype=np.float64),
            "cluster_eta2": 0.0,
        }
    total_ss = float(np.sum((log_lib - log_lib.mean()) ** 2))
    if total_ss > 0.0:
        between_ss = 0.0
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                between_ss += float(mask.sum()) * (float(log_lib[mask].mean()) - float(log_lib.mean())) ** 2
        eta2 = float(between_ss / total_ss)
    else:
        eta2 = 0.0

    tree = model.linkage_
    members = {c: np.flatnonzero(labels == c) for c in range(k)}
    split_r = np.empty(len(tree), dtype=np.float64)
    for step in range(len(tree)):
        left_id = int(tree[step, 0])
        right_id = int(tree[step, 1])
        li = members[left_id]
        ri = members[right_id]
        both = np.concatenate((li, ri))
        members[k + step] = both
        if len(li) == 0 or len(ri) == 0:
            split_r[step] = 0.0
            continue
        vals = log_lib[both]
        if np.allclose(vals, vals[0]):
            split_r[step] = 0.0
            continue
        ranks = _average_ranks(vals)
        side = np.empty(len(both), dtype=np.float64)
        side[:len(li)] = 0.0
        side[len(li):] = 1.0
        r_c = ranks - ranks.mean()
        s_c = side - side.mean()
        denom = float(np.linalg.norm(r_c) * np.linalg.norm(s_c))
        split_r[step] = abs(float((r_c @ s_c) / denom)) if denom > 0.0 else 0.0
    return {
        "source": str(source),
        "split_spearman_r": split_r,
        "cluster_eta2": eta2,
    }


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

    def _pack_model(m: Fissure) -> dict:
        payload = {
            "n_clusters": int(m.n_clusters_),
            "linkage": np.asarray(m.linkage_, dtype=np.float64),
            "stats": {str(k): int(v) for k, v in m.stats_.items()},
            "origin_ref": np.asarray(m._origin_, dtype=np.float64),
            "scale_ref": float(m._scale_),
            "mean_ref": np.asarray(m._mean_, dtype=np.float64),
            "labels_ref": np.asarray(m._labels_ref, dtype=np.int32),
            "rho_ref": np.asarray(m._rho_ref, dtype=np.float64),
            "tau2_ref": np.asarray(m._tau2_ref, dtype=np.float64),
            "k_ref": int(m._k_ref),
            "is_megascale": bool(m._is_megascale),
            "X_ref": np.asarray(m._X_ref, dtype=np.float64),
            "counts_ref": m._counts_ref,
        }
        if m._candidate_joins is not None and len(m._candidate_joins):
            if m._candidate_labels_ref is not None:
                payload["candidate_labels_ref"] = np.asarray(m._candidate_labels_ref, dtype=np.int32)
            payload["candidate_joins"] = np.asarray(m._candidate_joins, dtype=np.int32)
        if m._children is not None:
            payload["cc_labels_ref"] = np.asarray(m._cc_labels_ref, dtype=np.int32)
            payload["cc_leaf_maps"] = {str(i): np.asarray(lm, dtype=np.int32) for i, lm in enumerate(m._cc_leaf_maps)}
            if m._cc_cand_maps is not None:
                payload["cc_cand_maps"] = {str(i): np.asarray(cm, dtype=np.int32) for i, cm in enumerate(m._cc_cand_maps)}
            payload["cc_children"] = {str(i): _pack_model(ch) for i, ch in enumerate(m._children)}
        return payload

    uns_payload = _pack_model(model)
    uns_payload["params"] = {"device": str(device), **source}

    lib, lib_source, bad_counts_layer, saw_backed = _extract_library_sizes(target)
    if lib is not None and lib_source is not None:
        uns_payload["depth_association"] = _depth_association(model, lib, lib_source)
    else:
        if bad_counts_layer:
            warnings.warn(
                "layers['counts'] contains non-integer values and was skipped for depth_association; "
                "recording source='none'.",
                UserWarning,
                stacklevel=2,
            )
        uns_payload["depth_association"] = {
            "source": "backed_skipped" if (saw_backed and not bad_counts_layer) else "none",
            "split_spearman_r": np.empty(0, dtype=np.float64),
            "cluster_eta2": 0.0,
        }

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
    if "candidate_joins" in meta:
        model._candidate_joins = np.asarray(meta["candidate_joins"], dtype=np.int32)
        if "candidate_labels_ref" in meta:
            model._candidate_labels_ref = np.asarray(meta["candidate_labels_ref"], dtype=np.int32)
    if "cc_children" in meta:
        def _unpack_child(cm: dict) -> Fissure:
            ch = Fissure(device=device)
            ch._device_resolved_ = model._device_resolved_
            ch.n_clusters_ = int(cm["n_clusters"])
            ch.linkage_ = np.asarray(cm["linkage"], dtype=np.float64)
            ch.stats_ = {str(k): int(v) for k, v in cm["stats"].items()}
            ch._mean_ = np.asarray(cm["mean_ref"], dtype=np.float64)
            ch._origin_ = np.asarray(cm.get("origin_ref", np.zeros_like(ch._mean_)), dtype=np.float64)
            ch._scale_ = float(cm.get("scale_ref", 1.0))
            ch._labels_ref = np.asarray(cm["labels_ref"], dtype=np.int32)
            ch._counts_ref = np.asarray(cm.get("counts_ref", np.ones(len(ch._labels_ref))), dtype=np.int64)
            ch._rho_ref = np.asarray(cm["rho_ref"], dtype=np.float64)
            ch._tau2_ref = np.asarray(cm["tau2_ref"], dtype=np.float64)
            ch._k_ref = int(cm["k_ref"])
            ch._is_megascale = bool(cm["is_megascale"])
            ch._X_ref = np.ascontiguousarray(cm["X_ref"], dtype=np.float64)
            if "candidate_joins" in cm:
                ch._candidate_joins = np.asarray(cm["candidate_joins"], dtype=np.int32)
                if "candidate_labels_ref" in cm:
                    ch._candidate_labels_ref = np.asarray(cm["candidate_labels_ref"], dtype=np.int32)
            if "cc_children" in cm:
                n_ch = len(cm["cc_children"])
                ch._cc_labels_ref = np.asarray(cm["cc_labels_ref"], dtype=np.int32)
                ch._cc_leaf_maps = [np.asarray(cm["cc_leaf_maps"][str(i)], dtype=np.int32) for i in range(n_ch)]
                if "cc_cand_maps" in cm:
                    ch._cc_cand_maps = [np.asarray(cm["cc_cand_maps"][str(i)], dtype=np.int32) for i in range(n_ch)]
                ch._children = [_unpack_child(cm["cc_children"][str(i)]) for i in range(n_ch)]
            return ch

        n_ch = len(meta["cc_children"])
        model._cc_labels_ref = np.asarray(meta["cc_labels_ref"], dtype=np.int32)
        model._cc_leaf_maps = [np.asarray(meta["cc_leaf_maps"][str(i)], dtype=np.int32) for i in range(n_ch)]
        if "cc_cand_maps" in meta:
            model._cc_cand_maps = [np.asarray(meta["cc_cand_maps"][str(i)], dtype=np.int32) for i in range(n_ch)]
        model._children = [_unpack_child(meta["cc_children"][str(i)]) for i in range(n_ch)]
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
