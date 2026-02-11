import pytorch_lightning as pl
import torch
import torch.nn as nn
torch.set_float32_matmul_precision('medium')
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader, random_split
from models import build_model
from datasets import build_dataset
from utils.utils import set_seed, find_latest_checkpoint
from pytorch_lightning.callbacks import ModelCheckpoint
import hydra
from omegaconf import OmegaConf
import os
import wandb
import numpy as np
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import Subset


class SubsetWithAttributes(Subset):
    def __init__(self, dataset, indices):
        super().__init__(dataset, indices)
        self.__dict__.update(dataset.__dict__)
        self.collate_fn = getattr(dataset, 'collate_fn', None)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def train(cfg):
    set_seed(cfg.seed)
    OmegaConf.set_struct(cfg, False)  # Open the struct
    cfg = OmegaConf.merge(cfg, cfg.method)

    model = build_model(cfg)

    # train_set = build_dataset(cfg, missing=cfg.missing)
    # val_set = build_dataset(cfg, val=True, missing=cfg.missing)
    
    # Split to train/val set
    full_dataset = build_dataset(cfg, missing=cfg.missing)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, len(full_dataset)))
    # train_set, val_set = random_split(full_dataset, [train_size, val_size])
    # train_indices = sorted(list(np.random.choice(len(full_dataset), size=train_size, replace=False)))
    # val_indices = list([i for i in range(len(full_dataset)) if i not in train_indices])

    train_set = SubsetWithAttributes(full_dataset, train_indices)
    val_set = SubsetWithAttributes(full_dataset, val_indices)

    train_batch_size = max(cfg.method['train_batch_size'] // len(cfg.devices) // train_set.data_chunk_size, 1)
    eval_batch_size = max(cfg.method['eval_batch_size'] // len(cfg.devices) // val_set.data_chunk_size, 1)

    call_backs = []

    checkpoint_callback = ModelCheckpoint(
        monitor='val/brier_fde',  # Replace with your validation metric
        filename='{epoch}-{val/brier_fde:.2f}',
        save_top_k=1,
        mode='min',  # 'min' for loss/error, 'max' for accuracy
    )

    call_backs.append(checkpoint_callback)

    train_loader = DataLoader(
        train_set, batch_size=train_batch_size, num_workers=cfg.load_num_workers, drop_last=False,
        collate_fn=train_set.collate_fn)

    val_loader = DataLoader(
        val_set, batch_size=eval_batch_size, num_workers=cfg.load_num_workers, shuffle=False, drop_last=False,
        collate_fn=train_set.collate_fn)
    
    # disable Wandb when debug
    if cfg.debug:
        wandb_logger = None
    else:
        run = wandb.init(
            project=cfg.project_name,
            name=cfg.exp_name,
        )
        wandb_logger = WandbLogger(project=cfg.project_name, name=cfg.exp_name, id=cfg.exp_name)
    
    trainer = pl.Trainer(
        max_epochs=cfg.method.max_epochs,
        logger=wandb_logger,
        devices=1 if cfg.debug else cfg.devices,
        gradient_clip_val=None if cfg.model_name == 'APE' else cfg.method.grad_clip_norm,
        accelerator="cpu" if cfg.debug else "gpu",
        profiler="simple",
        strategy="auto" if cfg.debug else DDPStrategy(find_unused_parameters=True), # "ddp"
        # strategy="auto",
        callbacks=call_backs
    )

    # automatically resume training
    if cfg.ckpt_path is None and not cfg.debug:
        cfg.ckpt_path = find_latest_checkpoint(os.path.join(cfg.project_name, cfg.exp_name, 'checkpoints'))

    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=cfg.ckpt_path)


if __name__ == '__main__':
    train()
