"""Self-contained dataset produced by the simulation and consumed by the estimator."""
from __future__ import annotations

import json

import numpy as np


class Dataset:
    """Holds clean (noise-free) measurements + ground truth.

    Noise is *not* added here: the estimator adds per-seed noise so that the
    same dataset can drive Monte-Carlo trials (as in the paper).
    """

    def __init__(self, **kwargs):
        self.meta = kwargs.pop("meta", {})
        self.__dict__.update(kwargs)

    def save(self, path: str):
        data = {k: v for k, v in self.__dict__.items() if k != "meta"}
        data["meta_json"] = json.dumps(self.meta)
        np.savez_compressed(path, **data)

    @classmethod
    def load(cls, path: str) -> "Dataset":
        z = np.load(path, allow_pickle=False)
        data = dict(z)
        meta = json.loads(str(data.pop("meta_json")))
        ds = cls(meta=meta)
        ds.__dict__.update(data)
        return ds

    def summary(self) -> str:
        lines = ["Dataset summary:"]
        for k, v in self.__dict__.items():
            if k == "meta":
                continue
            if isinstance(v, np.ndarray):
                lines.append(f"  {k}: shape={v.shape} dtype={v.dtype}")
            else:
                lines.append(f"  {k}: {type(v).__name__}")
        for k, v in self.meta.items():
            lines.append(f"  meta[{k}] = {v}")
        return "\n".join(lines)
