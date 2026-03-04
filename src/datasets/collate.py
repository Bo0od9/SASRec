from typing import Any

import torch


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = torch.tensor([sample["history"]["lengths"] for sample in batch], dtype=torch.long)
    history_item_ids = torch.tensor([x for sample in batch for x in sample["history"]["item_id"]], dtype=torch.long)
    history_positions = torch.tensor([x for sample in batch for x in sample["history"]["positions"]], dtype=torch.long)
    label_item_ids = torch.tensor([x for sample in batch for x in sample["labels"]["item_id"]], dtype=torch.long)

    return {
        "history": {
            "item_id": history_item_ids,
            "lengths": lengths,
            "positions": history_positions,
        },
        "labels": {
            "item_id": label_item_ids,
        },
    }
