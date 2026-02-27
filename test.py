#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import json
import argparse
import os
import numpy as np
from torch.utils.data import DataLoader

from tools.tester import Tester
from tools.dataset import Dataset
from utils.split_utils import create_default_splits


with open('config.json', 'r') as f:
    config = json.load(f)

parser = argparse.ArgumentParser(description='CLFT and CLFCN Tresting')
parser.add_argument('-bb', '--backbone', required=True,
                    choices=['clfcn', 'clft'],
                    help='Use the backbone of training, clft or clfcn')
parser.add_argument('-m', '--mode', type=str, required=True,
                    choices=['rgb', 'lidar', 'cross_fusion'],
                    help='Output mode (lidar, rgb or cross_fusion)')
parser.add_argument('-p', '--path', type=str, default='./waymo_dataset/splits_clft/test_all.txt',
                    help='The path of the text file to test the model')
args = parser.parse_args()
np.random.seed(config['General']['seed'])
tester = Tester(config, args)

test_split = args.path
if not os.path.exists(test_split):
    _, _, test_split = create_default_splits(
        waymo_root='./waymo_dataset',
        out_dir='./waymo_dataset/splits_clft',
        seed=config['General']['seed']
    )
    print(f'Auto-generated test split: {test_split}')

test_data = Dataset(config, 'test', test_split)
print(f'Testing with the path {test_split}')
test_dataloader = DataLoader(test_data,
                             batch_size=config['General']['batch_size'],
                             shuffle=False,
                             pin_memory=True,
                             drop_last=True)

if args.backbone == 'clft':
    tester.test_clft(test_dataloader, args.mode)

elif args.backbone == 'clfcn':
    tester.test_clfcn(test_dataloader, args.mode)

else:
    sys.exit("A backbone must be specified! (clft or clfcn)")
