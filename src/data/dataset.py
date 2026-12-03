from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ETT_BORDERS = {
    "ETTh": (8640, 11520, 14400),
    "ETTm": (34560, 46080, 57600),
}
ETT_COLUMNS = ("date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")


class SlidingWindowDataset(Dataset):
    def __init__(self, data: np.ndarray, seq_len: int, pred_len: int):
        self.data = np.ascontiguousarray(data, dtype=np.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_samples = len(self.data) - seq_len - pred_len + 1
        if self.n_samples <= 0:
            raise ValueError(
                f"Split with {len(self.data)} rows cannot provide a window of "
                f"{seq_len} input rows and {pred_len} target rows."
            )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        origin = index + self.seq_len
        return (
            torch.from_numpy(self.data[index:origin]),
            torch.from_numpy(self.data[origin : origin + self.pred_len]),
        )


def load_series(
    path: Path,
    *,
    ett: bool = False,
    npz_key: str = "data",
    npz_feature: int = 0,
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    name = path.name.lower()
    if ett:
        if not name.endswith((".csv", ".csv.gz")):
            raise ValueError(f"Expected an ETT CSV, got {path}.")
        frame = pd.read_csv(path)
        if tuple(frame.columns) != ETT_COLUMNS:
            raise ValueError(f"Unexpected ETT columns or column order in {path}.")
        return frame.drop(columns="date").to_numpy(dtype=np.float32)

    if name.endswith(".npz"):
        with np.load(path, allow_pickle=False) as archive:
            if npz_key not in archive:
                raise ValueError(f"Array {npz_key!r} is missing from {path}.")
            data = np.asarray(archive[npz_key], dtype=np.float32)
        if data.ndim == 3:
            if not 0 <= npz_feature < data.shape[-1]:
                raise ValueError(f"Feature index {npz_feature} is out of range for {path}.")
            data = data[:, :, npz_feature]
    elif name.endswith((".txt", ".txt.gz")):
        frame = pd.read_csv(path, header=None)
        data = frame.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
    elif name.endswith((".csv", ".csv.gz")):
        frame = pd.read_csv(path)
        first = frame.columns[0]
        if frame[first].dtype == object or "date" in first.lower() or "time" in first.lower():
            frame = frame.drop(columns=first)
        data = frame.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
    else:
        raise ValueError(f"Expected a .csv, .txt, .csv.gz, .txt.gz, or .npz file, got {path}.")
    if data.ndim != 2 or not data.shape[0] or not data.shape[1]:
        raise ValueError(f"Expected a nonempty time-by-variable array in {path}, got {data.shape}.")
    return data


def build_splits(
    data: np.ndarray,
    borders: tuple[int, int, int],
    seq_len: int,
    pred_len: int,
) -> tuple[SlidingWindowDataset, SlidingWindowDataset, SlidingWindowDataset]:
    train_end, val_end, test_end = borders
    if not 0 < train_end < val_end < test_end <= len(data):
        raise ValueError(f"Split borders {borders} are invalid for {len(data)} input rows.")
    if seq_len <= 0 or seq_len > train_end or pred_len <= 0:
        raise ValueError(f"Invalid window lengths: seq_len={seq_len}, pred_len={pred_len}.")

    train_data = data[:train_end]
    mean = train_data.mean(axis=0, keepdims=True)
    std = train_data.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    normalized = (data[:test_end] - mean) / std

    return (
        SlidingWindowDataset(normalized[:train_end], seq_len, pred_len),
        SlidingWindowDataset(normalized[train_end - seq_len : val_end], seq_len, pred_len),
        SlidingWindowDataset(normalized[val_end - seq_len : test_end], seq_len, pred_len),
    )
