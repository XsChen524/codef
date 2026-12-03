from pathlib import Path

from torch.utils.data import DataLoader

from .dataset import ETT_BORDERS, build_splits, load_series


def get_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader, DataLoader, int]:
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    path = Path(data_cfg["path"])
    protocol = data_cfg.get("split_protocol", "ratio")
    if protocol != "ratio" and protocol not in ETT_BORDERS:
        raise ValueError(f"Unknown data split protocol: {protocol!r}")
    data = load_series(
        path,
        ett=protocol in ETT_BORDERS,
        npz_key=data_cfg.get("npz_key", "data"),
        npz_feature=data_cfg.get("npz_feature", 0),
    )
    if protocol == "ratio":
        train_end = int(len(data) * data_cfg["train_ratio"])
        val_len = int(len(data) * data_cfg["val_ratio"])
        borders = (train_end, train_end + val_len, len(data))
    else:
        borders = ETT_BORDERS[protocol]
    train, val, test = build_splits(
        data, borders, data_cfg["seq_len"], data_cfg["pred_len"]
    )
    options = {
        "batch_size": train_cfg["batch_size"],
        "num_workers": train_cfg.get("num_workers", 0),
        "pin_memory": True,
        "drop_last": False,
    }
    return (
        DataLoader(train, shuffle=True, **options),
        DataLoader(val, shuffle=False, **options),
        DataLoader(test, shuffle=False, **options),
        data.shape[1],
    )
