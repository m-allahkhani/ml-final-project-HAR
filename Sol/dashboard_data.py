"""
dashboard_data.py
-----------------
All numerical work for the HAR (WISDM) dashboard. No plotting library is needed here:
this module turns your notebook's pipeline into one plain-JSON payload that the
browser-side dashboard (dashboard.js) draws with Plotly.js.

Pipeline (same as PT1_student.ipynb):
    load_raw_wisdm() -> make_windows(51, 26) -> drop NaN windows
    -> participant-level split (configs/split_v1.json)
    -> Majority-class baseline + Logistic Regression baseline (C chosen on validation macro-F1)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PARTS = ("train", "validation", "test")
ORDER = ["Sitting", "Downstairs", "Jogging", "Upstairs", "Walking", "Standing"]
C_GRID = (0.001, 0.01, 0.1, 1, 10, 100)


# ----------------------------------------------------------------- helpers ----
def find_sol_root(start: Path | None = None) -> Path:
    """Locate the folder that contains src/har (works from notebooks/PTx/ or the repo root)."""
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "src" / "har").is_dir():
            return candidate
    raise RuntimeError("Sol/src/har not found; render the dashboard from inside the repository")


def id_key(v):
    """Sort participant ids numerically even when they are strings."""
    s = str(v).strip()
    try:
        return (0, float(s), s)
    except ValueError:
        return (1, 0.0, s)


def _clean(o):
    """Make an object JSON-safe: numpy -> python, NaN/inf -> None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def to_json(payload: dict) -> str:
    # "</" is escaped so the JSON can sit safely inside a <script> tag
    return json.dumps(_clean(payload), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")


# ------------------------------------------------------------- label handling ----
def make_label_normaliser(raw_frame: pd.DataFrame):
    """Window labels may be activity names or integer codes; always return the name."""
    pairs = raw_frame[["activity_code", "activity"]].drop_duplicates()
    code_to_name = {int(c): str(n) for c, n in zip(pairs["activity_code"], pairs["activity"])}
    by_lower = {n.lower(): n for n in code_to_name.values()}

    def one(label):
        s = str(label).strip()
        if s.lower() in by_lower:
            return by_lower[s.lower()]
        return code_to_name[int(float(s))]

    def many(labels):
        labels = np.asarray(labels)
        uniq = {u: one(u) for u in np.unique(labels)}
        return np.array([uniq[l] for l in labels], dtype=object)

    return many


# --------------------------------------------------------------- evaluation ----
def evaluate(y_true, y_pred, classes):
    """Same maths as the notebook's evaluate(): per-class P/R/F1, macro/weighted, confusion matrix."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    acc = float((y_true == y_pred).mean())
    rows = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"name": c, "precision": p, "recall": r, "f1": f, "support": tp + fn})
    df = pd.DataFrame(rows)
    sup = df["support"].to_numpy()
    total = int(sup.sum())
    macro = df[["precision", "recall", "f1"]].mean()
    weighted = df[["precision", "recall", "f1"]].mul(sup, axis=0).sum() / max(total, 1)
    rows.append({"name": "macro avg", **{k: float(macro[k]) for k in ("precision", "recall", "f1")},
                 "support": total})
    rows.append({"name": "weighted avg", **{k: float(weighted[k]) for k in ("precision", "recall", "f1")},
                 "support": total})
    rows.append({"name": "accuracy (micro)", "precision": acc, "recall": acc, "f1": acc, "support": total})
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    return {"accuracy": acc, "macro_f1": float(macro["f1"]), "n": total,
            "report": rows, "cm": cm.tolist()}


class MajorityClassClassifier:
    def fit(self, y):
        values, counts = np.unique(y, return_counts=True)
        self.classes_ = values
        self.majority_class_ = values[counts.argmax()]
        return self

    def predict(self, n):
        return np.full(n, self.majority_class_, dtype=self.classes_.dtype)


class LogisticRegressionClassifier:
    """Flattened window (51*3 = 153 features) -> StandardScaler -> LogisticRegression, C picked on validation macro-F1."""

    def __init__(self, c_grid=C_GRID):
        self.c_grid = c_grid

    @staticmethod
    def _flat(X):
        X = np.asarray(X)
        return X.reshape(len(X), -1)

    def fit(self, X_train, y_train, X_val, y_val):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler().fit(self._flat(X_train))
        Xtr = self.scaler.transform(self._flat(X_train))
        Xva = self.scaler.transform(self._flat(X_val))
        classes = list(np.unique(y_train))
        self.val_scores_, best = {}, -1.0
        for C in self.c_grid:
            m = LogisticRegression(C=C, max_iter=2000, random_state=0).fit(Xtr, y_train)
            f1 = evaluate(y_val, m.predict(Xva), classes)["macro_f1"]
            self.val_scores_[C] = f1
            if f1 > best:
                best, self.best_model_, self.best_C_ = f1, m, C
        return self

    def predict(self, X):
        return self.best_model_.predict(self.scaler.transform(self._flat(X)))


# ----------------------------------------------------------------- features ----
def window_features(X, labels, subjects, fs=None) -> pd.DataFrame:
    """Per-window features from the notebook (section 2.5)."""
    X = X.astype(np.float64)
    mag = np.linalg.norm(X, axis=2)
    mag_c = mag - mag.mean(axis=1, keepdims=True)
    f = pd.DataFrame({
        "label": labels, "subject": subjects,
        "mag_std": mag.std(axis=1),
        "mean_abs_diff": np.abs(np.diff(X, axis=1)).mean(axis=(1, 2)),
        "mag_mean_abs_diff": np.abs(np.diff(mag, axis=1)).mean(axis=1),
        "mean_cross_rate": (np.diff(np.sign(mag_c), axis=1) != 0).mean(axis=1),
    })
    spec = np.abs(np.fft.rfft(mag_c, axis=1)) ** 2
    spec[:, 0] = 0
    p = spec / (spec.sum(axis=1, keepdims=True) + 1e-12)
    f["spectral_entropy"] = -(p * np.log(p + 1e-12)).sum(axis=1)
    freqs = np.fft.rfftfreq(mag.shape[1], d=1.0 / fs if fs else 1.0)
    f["dominant_freq"] = freqs[spec.argmax(axis=1)]
    return f


FEATURE_METRICS = [
    ("mag_std", "Magnitude std"),
    ("mean_abs_diff", "Mean abs diff"),
    ("mag_mean_abs_diff", "Magnitude mean abs diff"),
    ("mean_cross_rate", "Mean-crossing rate"),
    ("spectral_entropy", "Spectral entropy"),
    ("dominant_freq", "Dominant frequency"),
]


def summarize_group(X) -> list:
    """[windows, x(mean,std,min,max), y(...), z(...), mag mean, mag std] for X of shape (n, win, 3)."""
    flat = X.reshape(-1, 3).astype(float)
    mag = np.linalg.norm(flat, axis=1)
    out = [int(X.shape[0])]
    for j in range(3):
        c = flat[:, j]
        out += [c.mean(), c.std(), c.min(), c.max()]
    out += [mag.mean(), mag.std()]
    return out


STAT_COLS = ["windows",
             "x_mean", "x_std", "x_min", "x_max",
             "y_mean", "y_std", "y_min", "y_max",
             "z_mean", "z_std", "z_min", "z_max",
             "mag_mean", "mag_std"]


# ---------------------------------------------------------------- the payload ----
def payload_from(raw_frame: pd.DataFrame, ws, split_cfg: dict | None = None,
                 max_windows: int = 8, split_source: str = "config",
                 c_grid=C_GRID) -> dict:
    """Build the whole dashboard payload from a raw frame + WindowSet-like object (X, labels, subjects, start_time, end_time)."""
    normalise = make_label_normaliser(raw_frame)

    X = np.asarray(ws.X)
    labels = normalise(ws.labels)
    subjects = np.asarray(ws.subjects).astype(str)
    start = np.asarray(ws.start_time, dtype=float)
    end = np.asarray(ws.end_time, dtype=float)
    n_before = len(X)

    # drop windows that contain NaN (same as the notebook)
    ok = ~np.isnan(X).any(axis=(1, 2))
    n_dropped = int((~ok).sum())
    X, labels, subjects, start, end = X[ok], labels[ok], subjects[ok], start[ok], end[ok]
    window_size = int(X.shape[1])

    present = set(labels.tolist())
    activities = [a for a in ORDER if a in present] + sorted(a for a in present if a not in ORDER)
    classes = sorted(present)                      # alphabetical, as in the notebook
    users = sorted(set(subjects.tolist()), key=id_key)

    # ---------------------------------------------------------- split
    if split_cfg is None:
        ids = sorted(users, key=id_key)
        n = len(ids)
        n_tr, n_va = round(0.6 * n), round(0.15 * n)
        split_ids = {"train": set(ids[:n_tr]), "validation": set(ids[n_tr:n_tr + n_va]),
                     "test": set(ids[n_tr + n_va:])}
        split_source = "fallback 60/15/25 split by sorted participant id (split_v1.json not found)"
    else:
        split_ids = {p: set(map(str, split_cfg[p])) for p in PARTS}
    masks = {p: np.isin(subjects, list(split_ids[p])) for p in PARTS}
    unassigned = int((~np.logical_or.reduce(list(masks.values()))).sum())

    # ---------------------------------------------------------- overview
    rec_act = raw_frame["activity"].value_counts()
    rec_user = raw_frame["user_id"].astype(int).value_counts().sort_index()
    overview = {
        "records_per_activity": {a: int(rec_act.get(a, 0)) for a in activities},
        "records_per_user": {str(k): int(v) for k, v in rec_user.items()},
        "windows_per_activity": {a: int((labels == a).sum()) for a in activities},
        "n_records": int(len(raw_frame)),
    }
    split = {
        "participants": {p: sorted(set(subjects[masks[p]].tolist()), key=id_key) for p in PARTS},
        "windows": {p: int(masks[p].sum()) for p in PARTS},
        "activity_windows": {p: {a: int(((labels == a) & masks[p]).sum()) for a in activities} for p in PARTS},
        "source": split_source, "unassigned_windows": unassigned,
    }

    # ---------------------------------------------------------- signals (embedded windows)
    signals, stats_rows = {}, []
    for u in users:
        mu = subjects == u
        for a in activities:
            idx = np.flatnonzero(mu & (labels == a))
            if len(idx) == 0:
                continue
            stats_rows.append([u, a] + summarize_group(X[idx]))
            pick = np.unique(np.linspace(0, len(idx) - 1, min(len(idx), max_windows)).round().astype(int))
            signals.setdefault(u, {})[a] = {
                "n": int(len(idx)),
                "win": [int(k) + 1 for k in pick],                       # 1-based window number inside this group
                "dur": [round(float(end[idx[k]] - start[idx[k]]), 4) for k in pick],
                "data": [np.round(X[idx[k]], 2).reshape(-1).tolist() for k in pick],   # interleaved x,y,z
            }

    # ---------------------------------------------------------- features + gravity
    feats = window_features(X, labels, subjects)
    g = feats.groupby("label")[[m for m, _ in FEATURE_METRICS]]
    fmean, fstd = g.mean(), g.std()
    features = {
        "metrics": [{"key": k, "label": l} for k, l in FEATURE_METRICS],
        "mean": {a: fmean.loc[a].to_dict() for a in activities},
        "std": {a: fstd.loc[a].to_dict() for a in activities},
    }

    gravity = None
    static = [a for a in ("Sitting", "Standing") if a in present]
    if static:
        sm = np.isin(labels, static)
        gm = X[sm].astype(float).mean(axis=1)
        norm = np.linalg.norm(gm, axis=1)
        di = np.abs(gm).argmax(axis=1)
        sign = np.sign(gm[np.arange(len(gm)), di])
        dom = np.where(sign > 0, "+", "-") + np.array(["x", "y", "z"])[di]
        lab = labels[sm]
        gravity = {"activities": static, "norm": {}, "axis_mean": {}, "dominant": {}}
        for a in static:
            m = lab == a
            gravity["norm"][a] = {"mean": norm[m].mean(), "std": norm[m].std(ddof=1) if m.sum() > 1 else 0.0,
                                  "min": norm[m].min(), "max": norm[m].max()}
            gravity["axis_mean"][a] = gm[m].mean(axis=0).tolist()
            vals, cnt = np.unique(dom[m], return_counts=True)
            gravity["dominant"][a] = {v: c / m.sum() for v, c in zip(vals, cnt)}

    # ---------------------------------------------------------- raw magnitude box + ranges
    fr = raw_frame.dropna(subset=["x", "y", "z"])
    mag = np.sqrt(fr["x"].to_numpy(float) ** 2 + fr["y"].to_numpy(float) ** 2 + fr["z"].to_numpy(float) ** 2)
    act_arr = fr["activity"].to_numpy()
    boxes, ranges = {}, {}
    for a in activities:
        m = mag[act_arr == a]
        if len(m) == 0:
            continue
        q1, med, q3 = np.percentile(m, [25, 50, 75])
        iqr = q3 - q1
        boxes[a] = {"q1": q1, "median": med, "q3": q3, "mean": m.mean(), "std": m.std(),
                    "lower": m[m >= q1 - 1.5 * iqr].min(), "upper": m[m <= q3 + 1.5 * iqr].max(),
                    "min": m.min(), "max": m.max(), "n": int(len(m))}
        sub = fr.loc[act_arr == a, ["x", "y", "z"]].astype(float)
        ranges[a] = {"min": sub.min().tolist(), "max": sub.max().tolist(),
                     "range": (sub.max() - sub.min()).tolist()}

    # ---------------------------------------------------------- baselines
    y_all = labels
    y_tr = y_all[masks["train"]]
    models = {}

    maj = MajorityClassClassifier().fit(y_tr)
    models["Majority class"] = {
        "description": f"Always predicts the most frequent training class ({maj.majority_class_}).",
        "parts": {p: evaluate(y_all[masks[p]], maj.predict(int(masks[p].sum())), classes) for p in PARTS},
    }

    lr = LogisticRegressionClassifier(c_grid).fit(X[masks["train"]], y_tr,
                                                  X[masks["validation"]], y_all[masks["validation"]])
    models["Logistic regression"] = {
        "description": (f"Flattened {window_size}x3 window -> StandardScaler -> LogisticRegression. "
                        f"C picked on validation macro-F1 (best C = {lr.best_C_:g})."),
        "best_C": lr.best_C_,
        "val_scores": [{"C": float(c), "macro_f1": float(s)} for c, s in lr.val_scores_.items()],
        "parts": {p: evaluate(y_all[masks[p]], lr.predict(X[masks[p]]), classes) for p in PARTS},
    }

    return {
        "meta": {
            "window_size": window_size,
            "step_size": int(getattr(ws, "step_size", 0)),
            "n_windows": int(len(X)), "n_windows_before_nan_drop": int(n_before), "n_nan_windows_dropped": n_dropped,
            "n_participants": len(users), "n_activities": len(activities),
            "activities": activities, "classes": classes, "users": users,
            "max_windows_per_group": max_windows,
        },
        "overview": overview,
        "split": split,
        "signals": signals,
        "stat_cols": STAT_COLS,
        "stats": stats_rows,
        "features": features,
        "gravity": gravity,
        "boxes": boxes,
        "ranges": ranges,
        "models": models,
    }


# ------------------------------------------------------------ real-data entry ----
def build_payload(window_size: int = 51, step_size: int = 26, max_windows: int = 8,
                  sol_root: Path | None = None) -> dict:
    """Entry point used by the Quarto document: needs your repo's `har` package and split_v1.json."""
    sol_root = Path(sol_root) if sol_root else find_sol_root()
    sys.path.insert(0, str(sol_root / "src"))
    from har.data import load_raw_wisdm, make_windows

    raw_frame = load_raw_wisdm()
    ws = make_windows(raw_frame, window_size=window_size, step_size=step_size)

    cfg_path = sol_root / "configs" / "split_v1.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
    return payload_from(raw_frame, ws, cfg, max_windows=max_windows,
                        split_source=f"{cfg_path.name}")
