import numpy as np


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(p.shape[1])[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def rps(p: np.ndarray, y: np.ndarray) -> float:
    """Ranked probability score for ordered H/D/A outcomes (lower is better)."""
    onehot = np.eye(3)[y]
    cp, co = np.cumsum(p, 1)[:, :2], np.cumsum(onehot, 1)[:, :2]
    return float(np.mean(np.sum((cp - co) ** 2, axis=1) / 2))
