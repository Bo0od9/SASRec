from typing import Any

import polars as pl
from torch.utils.data import Dataset


class YambdaDataset(Dataset):
    def __init__(self, data_path: str, max_seq_len: int, **kwargs) -> None:
        super().__init__()
        self.df = pl.read_parquet(data_path)
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return self.df.shape[0]

    def __getitem__(self, index: int) -> dict[str, dict[str, Any]]:
        row = self.df.row(index=index, named=True)
        items = row["item_id"]

        if len(items) > self.max_seq_len + 1:
            items = items[-(self.max_seq_len + 1) :]

        history_items = items[:-1]
        label_items = items[1:]
        length = len(history_items)
        positions = list(range(length))

        return {
            "history": {
                "item_id": list(map(int, history_items)),
                "lengths": int(length),
                "positions": positions,
            },
            "labels": {
                "item_id": list(map(int, label_items)),
            },
        }
