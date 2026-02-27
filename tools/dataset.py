#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataloader python script

Created on May 13rd, 2021

TODO: get the iseauto dataset dataloder part done.
"""
import os
import cv2
import numpy as np
from glob import glob
from PIL import Image

import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from utils.helpers import waymo_anno_class_relabel
from utils.lidar_process import open_lidar_images
from utils.data_augment import ImageDataAugment


def lidar_dilation(X, Y, Z):
    kernel = np.ones((3, 3), np.uint8)
    X_dilation = cv2.dilate(np.array(X).astype(np.float32), kernel,
                            iterations=1)
    Y_dilation = cv2.dilate(np.array(Y).astype(np.float32), kernel,
                            iterations=1)
    Z_dilation = cv2.dilate(np.array(Z).astype(np.float32), kernel,
                            iterations=1)

    X_dilation = TF.to_pil_image(X_dilation.astype(np.float32))
    Y_dilation = TF.to_pil_image(Y_dilation.astype(np.float32))
    Z_dilation = TF.to_pil_image(Z_dilation.astype(np.float32))
    return X_dilation, Y_dilation, Z_dilation


class Dataset(object):
    def __init__(self, config, split=None, path=None):
        np.random.seed(789)
        self.config = config

        list_examples_file = open(path, 'r')
        self.list_examples_cam = np.array(list_examples_file.read().splitlines())
        # 把“样本路径列表文件”里的每一行读出来，变成一个可按索引访问的样本列表。
        list_examples_file.close()

        if split == 'train':  # only augment for training.
            self.p_flip = config['Dataset']['transforms']['p_flip']
            self.p_crop = config['Dataset']['transforms']['p_crop']
            self.p_rot = config['Dataset']['transforms']['p_rot']
        else:
            self.p_flip = 0
            self.p_crop = 0
            self.p_rot = 0

        self.img_size = config['Dataset']['transforms']['resize']

        # 把 RGB 图像统一缩放到固定尺寸 → 转成 PyTorch Tensor → 做数值归一化，使其适合神经网络输入。
        self.rgb_normalize = transforms.Compose([transforms.Resize((self.img_size, self.img_size),
                                                interpolation=transforms.InterpolationMode.BILINEAR),
                                                transforms.ToTensor(),
                                                transforms.Normalize(
                                                mean=config['Dataset']['transforms']['image_mean'],
                                                std=config['Dataset']['transforms']['image_std'])])
        
        # 把语义分割标签（anno）缩放到固定大小，同时“一丁点都不改”每个像素的类别编号。
        self.anno_resize = transforms.Resize((self.img_size, self.img_size),
                                             interpolation=transforms.InterpolationMode.NEAREST)
        self.lidar_channel_dirs = tuple(
            self.config['Dataset'].get('lidar_channel_dirs', ['range', 'reflectivity', 'signal'])
        )

    def _resolve_rgb_path(self, rel_or_abs_path, dataroot):
        if os.path.isabs(rel_or_abs_path) and os.path.exists(rel_or_abs_path):
            return rel_or_abs_path

        candidates = [
            os.path.join(dataroot, rel_or_abs_path),
            os.path.join(dataroot, rel_or_abs_path.replace('/camera/', '/RGB/').replace('.png', '.jpg')),
            os.path.join(dataroot, rel_or_abs_path.replace('/camera/', '/RGB/')),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(f'RGB image not found for split entry: {rel_or_abs_path}')

    def _resolve_annotation_path(self, cam_path):
        cam_dir = os.path.dirname(cam_path)
        scene_root = os.path.dirname(cam_dir)
        anno_dir = os.path.join(scene_root, 'annotation')

        stem = os.path.splitext(os.path.basename(cam_path))[0]
        anno_candidates = [
            os.path.join(anno_dir, f'{stem}_mask.png'),
            os.path.join(anno_dir, f'{stem}.png'),
        ]
        if "__l515_png" in stem:
            sample_prefix = stem.split("__l515_png")[0]
            anno_candidates.extend(sorted(glob(os.path.join(anno_dir, f'{sample_prefix}*mask.png'))))
            anno_candidates.extend(sorted(glob(os.path.join(anno_dir, f'{sample_prefix}*.png'))))

        for anno_path in anno_candidates:
            if os.path.exists(anno_path):
                return anno_path
        raise FileNotFoundError(f'Annotation image not found for RGB: {cam_path}')

    def _resolve_lidar_root(self, cam_path):
        cam_dir = os.path.dirname(cam_path)
        scene_root = os.path.dirname(cam_dir)
        lidar_root = os.path.join(scene_root, 'Lidar')
        if not os.path.isdir(lidar_root):
            raise FileNotFoundError(f'LiDAR root folder not found: {lidar_root}')
        return lidar_root

    def __len__(self):
        return len(self.list_examples_cam)

    def __getitem__(self, idx):# 取第 idx 个样本（核心）
        if torch.is_tensor(idx):
            idx = idx.tolist()
        dataroot = './waymo_dataset/'

        cam_rel_or_abs = self.list_examples_cam[idx]
        cam_path = self._resolve_rgb_path(cam_rel_or_abs, dataroot)
        anno_path = self._resolve_annotation_path(cam_path)
        lidar_root = self._resolve_lidar_root(cam_path)

        rgb = Image.open(cam_path).convert('RGB')
        anno = waymo_anno_class_relabel(Image.open(anno_path))  # Tensor [1, H, W]
        X, Y, Z = open_lidar_images(cam_path, lidar_root, self.lidar_channel_dirs)

        data_augment = ImageDataAugment(
            self.config, self.p_flip, self.p_crop, self.p_rot, rgb, anno, X, Y, Z
        )

        aug_list = ['random_horizontal_flip', 'random_crop', 'random_rotate']
        for proc_name in aug_list:
            augment_proc = getattr(data_augment, proc_name)
            rgb, anno, X, Y, Z = augment_proc()

        # 保存原始 RGB（未裁剪/未 normalize 的版本），便于可视化/评估
        rgb_orig = transforms.ToTensor()(rgb.copy())


        rgb = self.rgb_normalize(rgb)  # Tensor [3, 384, 384]
        anno = self.anno_resize(anno).squeeze(0)  # Tensor


        X, Y, Z = lidar_dilation(X, Y, Z)
        X = transforms.Resize((self.img_size, self.img_size))(X)
        Y = transforms.Resize((self.img_size, self.img_size))(Y)
        Z = transforms.Resize((self.img_size, self.img_size))(Z)

        X = TF.to_tensor(np.array(X))
        Y = TF.to_tensor(np.array(Y))
        Z = TF.to_tensor(np.array(Z))


        # 拼成 LiDAR “三通道图”：形状跟 RGB 一样方便网络处理
        lid_images = torch.cat((X, Y, Z), 0)

        return {'rgb': rgb, 'rgb_orig': rgb_orig,
                'lidar': lid_images, 'anno': anno}
