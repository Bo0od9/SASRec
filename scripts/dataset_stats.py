from prepare_yambda_dataset import prepare_yambda_data


def main():
    print("Initializing dataset...")
    train_df, valid_df, num_items = prepare_yambda_data()
    num_users = train_df.height
    num_interactions = train_df["item_id"].list.len().sum()
    density = num_interactions / (num_users * num_items) * 100

    print("\n" + "=" * 40)
    print("DATASET STATISTICS (Training Data)")
    print("=" * 40)
    print(f"Unique Users:       {num_users:,}")
    print(f"Unique Items:       {num_items:,}")
    print(f"Total Interactions: {num_interactions:,}")
    print(f"Density:            {density:.5f}%")
    print("=" * 40)


if __name__ == "__main__":
    main()
