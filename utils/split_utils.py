#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import random
from glob import glob


def _to_waymo_relpath(abs_path, waymo_root):
    rel = os.path.relpath(abs_path, waymo_root)
    return rel.replace(os.sep, "/")


def create_default_splits(
    waymo_root="./waymo_dataset",
    out_dir="./waymo_dataset/splits_clft",
    train_ratio=0.6,
    val_ratio=0.2,
    seed=0,
):
    """
    Build train/val/test split txt files from waymo_dataset/train/RGB.
    Returns absolute file paths of generated split files.
    """
    rgb_dir = os.path.join(waymo_root, "train", "RGB")
    rgb_images = sorted(glob(os.path.join(rgb_dir, "*.jpg")))
    if not rgb_images:
        raise FileNotFoundError(f"No RGB samples found in: {rgb_dir}")

    rnd = random.Random(seed)
    rnd.shuffle(rgb_images)

    n = len(rgb_images)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)

    train_list = rgb_images[:n_train]
    val_list = rgb_images[n_train:n_train + n_val]
    test_list = rgb_images[n_train + n_val:]
    if not test_list:
        test_list = rgb_images[-1:]
        val_list = val_list[:-1] if len(val_list) > 1 else val_list

    os.makedirs(out_dir, exist_ok=True)
    train_path = os.path.join(out_dir, "train_all.txt")
    val_path = os.path.join(out_dir, "early_stop_valid.txt")
    test_path = os.path.join(out_dir, "test_all.txt")

    with open(train_path, "w", encoding="utf-8") as f:
        f.write("\n".join(_to_waymo_relpath(p, waymo_root) for p in train_list))
    with open(val_path, "w", encoding="utf-8") as f:
        f.write("\n".join(_to_waymo_relpath(p, waymo_root) for p in val_list))
    with open(test_path, "w", encoding="utf-8") as f:
        f.write("\n".join(_to_waymo_relpath(p, waymo_root) for p in test_list))

    return os.path.abspath(train_path), os.path.abspath(val_path), os.path.abspath(test_path)
