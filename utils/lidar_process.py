#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
lidar open and crop and value reading operations

Created on May 13rd, 2021


lidar_data = {
'3d_points': np.ndarray,          # (N, 3)
'camera_coordinates': np.ndarray  # (N, 3)
}

3d_points =
[
[a1, b1, c1],
[a2, b2, c2],
...
[aN, bN, cN] 
]



camera_coordinates =
[
[cam_id, u, v],
[cam_id, u, v],
...
]

every lidar point corresponds to a camera coordinate

'''


import pickle
import os
from glob import glob
import numpy as np
import torchvision.transforms.v2.functional as TF
from PIL import Image


def open_lidar(lidar_path, w_ratio, h_ratio, lidar_mean, lidar_std):

    # 将均值和标准差转为 numpy array，方便后续向量化运算。
    mean_lidar = np.array(lidar_mean)
    std_lidar = np.array(lidar_std)

    #以二进制方式读取 pickle 文件 lidar_data 是一个字典（dict）
    file = open(lidar_path, 'rb')
    lidar_data = pickle.load(file)
    file.close()

    points3d = lidar_data['3d_points']

    camera_coord = lidar_data['camera_coordinates']

    # 选取前向摄像头
    mask = camera_coord[:, 0] == 1
    # 选取前向摄像头对应的点云的点
    points3d = points3d[mask, :]

    # 只保留前向摄像头的像素点坐标(u,v)，去掉 cam_id
    camera_coord = camera_coord[mask, 1:3]

    # 归一化点云坐标 即使用均值和标准差进行归一化
    x_lid = (points3d[:, 1] - mean_lidar[0])/std_lidar[0]
    y_lid = (points3d[:, 2] - mean_lidar[1])/std_lidar[1]
    z_lid = (points3d[:, 0] - mean_lidar[2])/std_lidar[2]


    # 这两行的作用是：把 LiDAR 点在“原始图像上的投影像素坐标”，映射到“缩放后新图像上的像素坐标”，从而得到每个雷达点在新图像中的对应位置
    # 注意这里的除法是针对每个元素进行的 
    # 因为神经网络的输入图像常常是缩放过的
    camera_coord[:, 1] = (camera_coord[:, 1]/h_ratio).astype(int)
    camera_coord[:, 0] = (camera_coord[:, 0]/w_ratio).astype(int)

    points_set = np.stack((x_lid, y_lid, z_lid), axis=1).astype(np.float32)

    return points_set, camera_coord


def crop_pointcloud(points_set_or, camera_coord_or, i, j, h, w):
    # crop_pointcloud(points_set_or, camera_coord_or, i, j, h, w)
    # 这个函数做的是：在图像上裁剪一个窗口 (top=i, left=j, height=h, width=w)，只保留投影落在窗口内部的 LiDAR 点。
    # 图像裁剪 + 点云同步裁剪
    points_set = np.copy(points_set_or)
    camera_coord = np.copy(camera_coord_or)

    camera_coord[:, 1] -= i
    camera_coord[:, 0] -= j
    selected_i = np.logical_and(
                        camera_coord[:, 1] >= 0, camera_coord[:, 1] < h)
    selected_j = np.logical_and(
                        camera_coord[:, 0] >= 0, camera_coord[:, 0] < w)
    selected = np.logical_and(selected_i, selected_j)
    points_set = points_set[selected, :]
    camera_coord = camera_coord[selected, :]

    return points_set, camera_coord, selected


def get_unresized_lid_img_val(h, w, points_set, camera_coord):
    # 把每个 LiDAR 点 points_set[i] = (x,y,z) 按其投影像素 camera_coord[i] = (u,v) 填到图像网格 X[v,u], Y[v,u], Z[v,u]
    # 目标：生成与 crop 尺寸一致的三张二维“稀疏图” X/Y/Z
    # 这个函数确实生成了 3 张二维的单通道图像，分别对应 X / Y / Z
    # 是的，h 和 w 应该 对应 camera_coord 所在的那张“原始相机图像坐标系”的高和宽；否则这个函数在语义上就是不一致的

    X = np.zeros((h, w))
    Y = np.zeros((h, w))
    Z = np.zeros((h, w))

    rows = np.floor(camera_coord[:, 1])
    cols = np.floor(camera_coord[:, 0])

    X[(rows.astype(int), cols.astype(int))] = points_set[:, 0]
    Y[(rows.astype(int), cols.astype(int))] = points_set[:, 1]
    Z[(rows.astype(int), cols.astype(int))] = points_set[:, 2]

    X = TF.to_pil_image(X.astype(np.float32))
    Y = TF.to_pil_image(Y.astype(np.float32))
    Z = TF.to_pil_image(Z.astype(np.float32))

    return X, Y, Z


def get_resized_lid_img_val(crop_size, h, w, points_set, camera_coord):
    # 把点云投影到原图像平面上的像素坐标 (camera_coord) 线性缩放到一个 crop_size × crop_size 的新平面，然后在新平面上做三张稀疏图 X/Y/Z。
    X = np.zeros((crop_size, crop_size))
    Y = np.zeros((crop_size, crop_size))
    Z = np.zeros((crop_size, crop_size))

    rows = np.floor(camera_coord[:, 1]*crop_size/h)
    cols = np.floor(camera_coord[:, 0]*crop_size/w)

    X[(rows.astype(int), cols.astype(int))] = points_set[:, 0]
    Y[(rows.astype(int), cols.astype(int))] = points_set[:, 1]
    Z[(rows.astype(int), cols.astype(int))] = points_set[:, 2]

    X = TF.to_pil_image(X.astype(np.float32))
    Y = TF.to_pil_image(Y.astype(np.float32))
    Z = TF.to_pil_image(Z.astype(np.float32))

    return X, Y, Z


def _extract_sample_prefix(cam_path):
    stem = os.path.splitext(os.path.basename(cam_path))[0]
    if "__l515_png" in stem:
        return stem.split("__l515_png")[0]

    parts = stem.split("__")
    if len(parts) >= 2:
        return "__".join(parts[:2])
    return stem


def _find_lidar_channel_image(channel_dir, sample_prefix):
    channel_name = os.path.basename(os.path.normpath(channel_dir)).lower()
    suffix_map = {
        "range": "range_img",
        "reflectivity": "reflectivity_img",
        "signal": "signal_img",
    }
    expected_suffix = suffix_map.get(channel_name, f"{channel_name}_img")
    preferred = os.path.join(channel_dir, f"{sample_prefix}__{expected_suffix}.png")
    if os.path.exists(preferred):
        return preferred

    matched = sorted(glob(os.path.join(channel_dir, f"{sample_prefix}__*.png")))
    if matched:
        return matched[0]

    raise FileNotFoundError(
        f"Could not find LiDAR image in {channel_dir} for sample prefix: {sample_prefix}"
    )


def open_lidar_images(cam_path, lidar_root, channel_dirs=("range", "reflectivity", "signal")):
    """
    Load three LiDAR channel images (single-channel) for one RGB sample.
    The matching key is inferred from RGB filename prefix.
    """
    sample_prefix = _extract_sample_prefix(cam_path)
    lidar_images = []

    for channel in channel_dirs:
        channel_dir = os.path.join(lidar_root, channel)
        if not os.path.isdir(channel_dir):
            raise FileNotFoundError(f"LiDAR channel directory not found: {channel_dir}")
        channel_img_path = _find_lidar_channel_image(channel_dir, sample_prefix)
        lidar_images.append(Image.open(channel_img_path).convert("F"))

    return tuple(lidar_images)
