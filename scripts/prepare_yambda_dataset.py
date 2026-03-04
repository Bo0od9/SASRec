import argparse
import json
import warnings
from pathlib import Path

import polars as pl

from datasets import load_dataset

warnings.filterwarnings("ignore", category=UserWarning)


def sequential_split_train_val_test(
    df: pl.LazyFrame,
    test_timestamp: int,
    val_size: int = 0,
    gap_size: int = 0,
    drop_non_train_items: bool = False,
    engine: str = "streaming",
) -> tuple[pl.LazyFrame, pl.LazyFrame | None, pl.LazyFrame]:
    def drop(df: pl.LazyFrame, unique_train_item_ids) -> pl.LazyFrame:
        if not drop_non_train_items:
            return df
        return df.select(
            "uid",
            pl.all()
            .exclude("uid")
            .list.gather(
                pl.col("item_id").list.eval(
                    pl.arg_where(pl.element().is_in(unique_train_item_ids.get_column("item_id").implode()))
                )
            ),
        ).filter(pl.col("item_id").list.len() > 0)

    train_timestamp = test_timestamp - gap_size - val_size - (gap_size if val_size != 0 else 0)
    assert gap_size >= 0
    assert val_size >= 0
    assert train_timestamp > 0

    df_lazy = df.lazy()

    train = df_lazy.select(
        "uid",
        pl.all()
        .exclude("uid")
        .list.gather(pl.col("timestamp").list.eval(pl.arg_where(pl.element() < train_timestamp))),
    ).filter(pl.col("item_id").list.len() > 0)

    unique_train_uids = train.select("uid").unique().collect(engine=engine)
    unique_train_item_ids = train.explode("item_id").select("item_id").unique().collect(engine=engine)

    validation = None
    if val_size != 0:
        validation = (
            df_lazy.select(
                "uid",
                pl.all()
                .exclude("uid")
                .list.gather(
                    pl.col("timestamp").list.eval(
                        pl.arg_where(
                            (pl.element() >= test_timestamp - val_size - gap_size)
                            & (pl.element() < test_timestamp - gap_size)
                        )
                    )
                ),
            )
            .with_columns(pl.col("uid").is_in(unique_train_uids.get_column("uid").implode()).alias("uid_in_train"))
            .filter("uid_in_train")
            .drop("uid_in_train")
        )
        validation = drop(validation, unique_train_item_ids).filter(pl.col("item_id").list.len() > 0)

    test = (
        df_lazy.select(
            "uid",
            pl.all()
            .exclude("uid")
            .list.gather(pl.col("timestamp").list.eval(pl.arg_where(pl.element() >= test_timestamp))),
        )
        .with_columns(pl.col("uid").is_in(unique_train_uids.get_column("uid").implode()).alias("uid_in_train"))
        .filter("uid_in_train")
        .drop("uid_in_train")
    )
    test = drop(test, unique_train_item_ids).filter(pl.col("item_id").list.len() > 0)

    return train, validation, test


def prepare_yambda_data():

    HOUR_SECONDS = 60 * 60
    DAY_SECONDS = 24 * HOUR_SECONDS
    VAL_SIZE = 1 * DAY_SECONDS
    TEST_SIZE = 1 * DAY_SECONDS
    LAST_TIMESTAMP = 26000000
    TEST_TIMESTAMP = LAST_TIMESTAMP - TEST_SIZE
    MIN_SEQ_LEN = 2

    print("Loading Yambda Dataset...")
    listens_data = load_dataset("yandex/yambda", data_dir="sequential/50m", data_files="listens.parquet")
    yambda_df = pl.from_arrow(listens_data["train"].data.table)

    # Keep only items with embeddings
    print("Filtering items to keep only those with embeddings...")
    embeddings_data = load_dataset("yandex/yambda", name="sequential-multievent-50m", data_files="embeddings.parquet")
    embeddings_df = pl.from_arrow(embeddings_data["train"].data.table).select("item_id").unique()

    # Filter
    cols = ["timestamp", "item_id", "is_organic", "played_ratio_pct", "track_length_seconds"]
    yambda_df = (
        yambda_df.filter(pl.col("uid") % 200 == 0)
        .explode(cols)
        .join(embeddings_df, on="item_id", how="inner")
        .filter((pl.col("is_organic") == 0) & (pl.col("played_ratio_pct") >= 50))
        .sort("timestamp")
        .group_by("uid", maintain_order=True)
        .agg([pl.col(col) for col in cols])
        .select(["uid", "timestamp", "item_id"])
    )

    # Remap IDs
    unique_items = (
        yambda_df.select(pl.col("item_id"))
        .explode(pl.col("item_id"))
        .unique()
        .sort(by="item_id")
        .with_row_index("new_item_id")
    )
    item_mapping = dict(zip(unique_items["item_id"], unique_items["new_item_id"]))
    yambda_df = yambda_df.with_columns(
        [
            pl.col("item_id")
            .map_elements(lambda items: [item_mapping[item] for item in items], return_dtype=pl.List(pl.UInt32))
            .alias("item_id")
        ]
    )

    train_events_df, valid_events_df, eval_events_df = sequential_split_train_val_test(
        yambda_df.lazy(), test_timestamp=TEST_TIMESTAMP, val_size=VAL_SIZE, gap_size=0, drop_non_train_items=False
    )
    train_events_df = train_events_df.collect()
    valid_events_df = valid_events_df.collect()
    eval_events_df = eval_events_df.collect()

    joined_events_df = train_events_df.join(valid_events_df, on="uid", how="left", suffix="_valid").join(
        eval_events_df, on="uid", how="left", suffix="_test"
    )

    train_data = train_events_df.filter(pl.col("item_id").list.len() >= MIN_SEQ_LEN).sort(by="uid")

    valid_data = (
        joined_events_df.filter(pl.col("item_id_valid").is_not_null())
        .with_columns(k=pl.int_ranges(1, pl.col("item_id_valid").list.len() + 1))
        .explode("k")
        .with_columns(
            item_id=pl.concat_list([pl.col("item_id"), pl.col("item_id_valid").list.slice(0, pl.col("k"))]),
            timestamp=pl.concat_list([pl.col("timestamp"), pl.col("timestamp_valid").list.slice(0, pl.col("k"))]),
        )
        .filter(pl.col("item_id").list.len() >= MIN_SEQ_LEN)
        .sort(["uid", "k"])
        .select(["uid", "timestamp", "item_id"])
    )

    return train_data, valid_data, len(item_mapping)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Yambda dataset and save to disk.")
    parser.add_argument("--output_dir", type=str, default="data/processed/yambda")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Starting preprocessing...")
    train_df, valid_df, num_items = prepare_yambda_data()

    print(f"Saving splits and metadata to {output_dir}")
    train_df.write_parquet(output_dir / "train.parquet")
    valid_df.write_parquet(output_dir / "valid.parquet")

    with open(output_dir / "metadata.json", "w") as f:
        json.dump({"num_items": num_items}, f)

    print("Done!")
