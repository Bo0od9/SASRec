import json

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.collate import collate_fn
from src.trainer import Trainer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging


@hydra.main(version_base=None, config_path="src/configs", config_name="sasrec")
def main(config):
    set_random_seed(config.trainer.seed)

    project_config = OmegaConf.to_container(config)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, project_config)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    with open("data/processed/yambda/metadata.json", "r") as f:
        metadata = json.load(f)
    num_items = metadata["num_items"]

    config.model.backbone.num_items = num_items

    train_dataset = instantiate(config.datasets.train)
    valid_dataset = instantiate(config.datasets.val)

    test_dataloader = instantiate(
        config.dataloader,
        dataset=valid_dataset,
        collate_fn=collate_fn,
        drop_last=False,
        shuffle=False,
    )
    train_dataloader = instantiate(
        config.dataloader,
        dataset=train_dataset,
        collate_fn=collate_fn,
        drop_last=True,
        shuffle=True,
    )
    dataloaders = {"train": train_dataloader, "val": test_dataloader}
    batch_transforms = {}

    model = instantiate(config.model).to(device)
    logger.info(model)

    loss_function = instantiate(config.loss_function).to(device)
    metrics = instantiate(config.metrics)

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = instantiate(config.optimizer, params=trainable_params)
    lr_scheduler = instantiate(config.lr_scheduler, optimizer=optimizer)

    epoch_len = config.trainer.get("epoch_len")

    trainer = Trainer(
        model=model,
        criterion=loss_function,
        metrics=metrics,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    trainer.train()


if __name__ == "__main__":
    main()
