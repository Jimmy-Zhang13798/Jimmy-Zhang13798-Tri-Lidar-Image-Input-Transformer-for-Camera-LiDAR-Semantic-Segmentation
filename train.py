#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import sys
import argparse
import os
import numpy as np

from torch.utils.data import DataLoader

from tools.trainer import Trainer
from tools.dataset import Dataset
from utils.split_utils import create_default_splits


with open('config.json', 'r') as f:
    config = json.load(f)

parser = argparse.ArgumentParser(description='CLFT and CLFCN Training')
parser.add_argument('-bb', '--backbone', required=True,
                    choices=['clfcn', 'clft'],
                    help='Use the backbone of training, clft or clfcn')
parser.add_argument('-m', '--mode', type=str, required=True,
                    choices=['rgb', 'lidar', 'cross_fusion'],
                    help='Output mode (lidar, rgb or cross_fusion)')
parser.add_argument('--train_split', type=str, default='./waymo_dataset/splits_clft/train_all.txt',
                    help='Path to train split txt')
parser.add_argument('--val_split', type=str, default='./waymo_dataset/splits_clft/early_stop_valid.txt',
                    help='Path to validation split txt')
args = parser.parse_args()
np.random.seed(config['General']['seed'])
trainer = Trainer(config, args)

train_split = args.train_split
val_split = args.val_split
if not os.path.exists(train_split) or not os.path.exists(val_split):
    train_split, val_split, _ = create_default_splits(
        waymo_root='./waymo_dataset',
        out_dir='./waymo_dataset/splits_clft',
        seed=config['General']['seed']
    )
    print(f'Auto-generated split files:\n  train: {train_split}\n  val:   {val_split}')

train_data = Dataset(config, 'train', train_split)
train_dataloader = DataLoader(train_data,
                              batch_size=config['General']['batch_size'],
                              shuffle=True,
                              pin_memory=True,
                              drop_last=True)

valid_data = Dataset(config, 'val', val_split)
valid_dataloader = DataLoader(valid_data,
                              batch_size=config['General']['batch_size'],
                              shuffle=True,
                              pin_memory=True,
                              drop_last=True)

if args.backbone == 'clft':
    trainer.train_clft(train_dataloader, valid_dataloader, modal=args.mode)

elif args.backbone == 'clfcn':
    trainer.train_clfcn(train_dataloader, valid_dataloader, modal=args.mode)

else:
    sys.exit("A backbone must be specified! (clft or clfcn)")


