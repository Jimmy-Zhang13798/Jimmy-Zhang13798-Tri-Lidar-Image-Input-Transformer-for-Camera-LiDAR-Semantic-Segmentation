#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import cv2
import torch
import numpy as np


label_colors_list = [
        (0, 0, 0),        # B
        (0, 255, 0),            # G
        (0, 0, 255),            # R
        (100, 100, 100)]

# all the classes that are present in the dataset
ALL_CLASSES = ['background', 'vehicle', 'human', 'ignore']

"""
This (`class_values`) assigns a specific class label to each of the classes.
For example, `vehicle=0`, `human=1`, and so on.
"""
class_values = [ALL_CLASSES.index(cls.lower()) for cls in ALL_CLASSES]# 结果就是 [0, 1, 2, 3].


def creat_dir(config):
    logdir_rgb = config['Log']['logdir_rgb']
    logdir_lidar = config['Log']['logdir_lidar']
    logdir_fusion = config['Log']['logdir_fusion']
    if not os.path.exists(logdir_rgb):
        os.makedirs(logdir_rgb)
        print(f'Making log directory {logdir_rgb}...')
    if not os.path.exists(logdir_lidar):
        os.makedirs(logdir_lidar)
        print(f'Making log directory {logdir_lidar}...')
    if not os.path.exists(logdir_fusion):
        os.makedirs(logdir_fusion)
        print(f'Making log directory {logdir_fusion}...')


    # 再分别创建子目录 progress_save，用于“早停触发时/中间过程保存”的 checkpoint
    if not os.path.exists(logdir_rgb + 'progress_save'):
        os.makedirs(logdir_rgb + 'progress_save')
    if not os.path.exists(logdir_lidar + 'progress_save'):
        os.makedirs(logdir_lidar + 'progress_save')
    if not os.path.exists(logdir_fusion + 'progress_save'):
        os.makedirs(logdir_fusion + 'progress_save')


def waymo_anno_class_relabel(annotation):
    """
    Reassign the indices of the objects in annotation(PointCloud);
    :parameter annotation: 0->ignore, 1->vehicle, 2->pedestrian, 3->sign,
                            4->cyclist, 5->background
    :return annotation: 0->background+sign, 1->vehicle
                            2->pedestrian+cyclist, 3->ignore
    """
    annotation = np.array(annotation)

    mask_ignore = annotation == 0
    mask_sign = annotation == 3
    mask_cyclist = annotation == 4
    mask_background = annotation == 5

    annotation[mask_sign] = 0
    annotation[mask_background] = 0
    annotation[mask_cyclist] = 2
    annotation[mask_ignore] = 3

    return torch.from_numpy(annotation).unsqueeze(0).long() # [H,W]->[1,H,W]


def waymo_anno_class_relabel_1(annotation):
    """
    Reassign the indices of the objects in annotation(PointCloud);
    :parameter annotation: 0->ignore, 1->vehicle, 2->pedestrian, 3->sign,
                            4->cyclist, 5->background
    :return annotation: 0->background, 1-> cyclist 2->pedestrain, 3->sign,
                            4->ignore+vehicle
    """
    annotation = np.array(annotation)

    mask_ignore = annotation == 0
    mask_vehicle = annotation == 1
    mask_cyclist = annotation == 4
    mask_background = annotation == 5

    annotation[mask_background] = 0
    annotation[mask_cyclist] = 1
    annotation[mask_ignore] = 4
    annotation[mask_vehicle] = 4

    return torch.from_numpy(annotation).unsqueeze(0).long() # [H,W]->[1,H,W]


def draw_test_segmentation_map(outputs):
    # 输入：outputs（每像素每类的分数）   输出：segmented_image（H×W×3 的彩色分割可视化图）

    labels = torch.argmax(outputs.squeeze(), dim=0).detach().cpu().numpy()
    # labels = outputs.squeeze().detach().cpu().numpy()
    red_map = np.zeros_like(labels).astype(np.uint8)
    green_map = np.zeros_like(labels).astype(np.uint8)
    black_map = np.zeros_like(labels).astype(np.uint8)

    for label_num in range(0, len(label_colors_list)):
        if label_num in class_values:
            idx = labels == label_num
            red_map[idx] = np.array(label_colors_list)[label_num, 0]
            green_map[idx] = np.array(label_colors_list)[label_num, 1]
            black_map[idx] = np.array(label_colors_list)[label_num, 2]

    segmented_image = np.stack([red_map, green_map, black_map], axis=2)
    return segmented_image


def image_overlay(image, segmented_image):
    # 把分割彩色图叠加到原图上

    alpha = 0.4  # how much transparency to apply
    beta = 1 - alpha  # alpha + beta should equal 1
    gamma = 0  # scalar added to each sum
    cv2.addWeighted(segmented_image, alpha, image, beta, gamma, image)
    return image


def save_model_dict(config, epoch, model, modality, optimizer, save_check=False):
    # 这个函数的作用是根据不同的模态，保存对应的 checkpoint 到指定路径

    sensor_modality = modality
    creat_dir(config)
    if save_check is False:
        if sensor_modality == 'rgb':
            torch.save({'epoch': epoch,
                        'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()},
                       config['Log']['logdir_rgb']+f"checkpoint_{epoch}.pth")
        elif sensor_modality == 'lidar':
            torch.save({'epoch': epoch,
                        'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()},
                       config['Log']['logdir_lidar']+f"checkpoint_{epoch}.pth")
        elif sensor_modality == 'cross_fusion':
            torch.save({'epoch': epoch,
                        'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()},
                       config['Log']['logdir_fusion']+f"checkpoint_{epoch}.pth")
    else:
        if sensor_modality == 'rgb':
            torch.save({'epoch': epoch,
                        'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()},
                       config['Log']['logdir_rgb']+'progress_save/'+f"checkpoint_{epoch}.pth")
        elif sensor_modality == 'lidar':
            torch.save({'epoch': epoch,
                        'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()},
                       config['Log']['logdir_lidar'] + 'progress_save/' + f"checkpoint_{epoch}.pth")
        elif sensor_modality == 'cross_fusion':
            torch.save({'epoch': epoch,
                        'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()},
                       config['Log']['logdir_fusion'] + 'progress_save/' + f"checkpoint_{epoch}.pth")


def adjust_learning_rate_clft(config, optimizer, epoch):
    # 按指数衰减学习率

    """Decay the learning rate based on schedule"""
    epoch_max = config['General']['epochs']
    momentum = config['CLFT']['lr_momentum']
    # lr = config['General']['dpt_lr'] * (1-epoch/epoch_max)**0.9
    lr = config['CLFT']['clft_lr'] * (momentum ** epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr


def adjust_learning_rate_clfcn(config, optimizer, epoch):
    # 多项式衰减学习率


    """Decay the learning rate based on schedule"""
    epoch_max = config['General']['epochs']
    coefficient = config['CLFCN']['lr_coefficient']
    lr = config['CLFCN']['clfcn_lr'] * (1 - epoch/epoch_max) ** coefficient
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr

# def adjust_learning_rate_semi(config, model, optimizer, epoch, epoch_max):
#     mid_epoch = epoch_max/2
#     if epoch <= mid_epoch:
#         if model == 'rgb':
#             lr = np.exp(-(1-epoch/mid_epoch)**2)*config['General']['fcn'][
#                 'lr_rgb_semi']
#         elif model == 'lidar':
#             lr = np.exp(-(1-epoch/mid_epoch)**2)*config['General']['fcn'][
#                 'lr_lidar_semi']
#         elif model == 'fusion':
#             lr = np.exp(-(1-epoch/mid_epoch)**2)*config['General']['fcn'][
#                 'lr_fusion_semi']
#     else:
#         if model == 'rgb':
#             lr = config['General']['fcn'][
#                 'lr_rgb_semi'] * (1 - epoch/epoch_max)**0.9
#         elif model == 'lidar':
#             lr = config['General']['fcn'][
#                 'lr_lidar_semi'] * (1 - epoch/epoch_max)**0.9
#         elif model == 'fusion':
#             lr = config['General']['fcn'][
#                 'lr_fusion_semi'] * (1 - epoch/epoch_max)**0.9
#
#     for param_group in optimizer.param_groups:
#         param_group['lr'] = lr
#
#     return lr


class EarlyStopping(object):
    #早停函数 当验证指标（比如 IoU）连续多次不再提升时，提前停止训练，并保存最后一次模型。

    def __init__(self, config):
        self.patience = config['General']['early_stop_patience']
        self.config = config
        self.best_param = None
        self.early_stop_trigger = False
        self.count = 0

    def __call__(self, valid_param, epoch, model, modality, optimizer):
        if self.best_param is None:
            self.best_param = valid_param
        elif valid_param <= self.best_param:
            self.count += 1
            print(f'Early Stopping Counter: {self.count} of {self.patience}')
            if self.count >= self.patience:
                self.early_stop_trigger = True
                print('Saving model for last epoch...')
                save_model_dict(self.config, epoch, model, modality, optimizer, True)
                print('Saving Model Complete')
                print('Early Stopping Triggered!')
        else:
            print(f'Vehicle IoU increased from {self.best_param:.4f} ' + f'to {valid_param:.4f}')
            self.best_param = valid_param
            save_model_dict(self.config, epoch, model, modality, optimizer)
            print('Saving Model...')
            self.count = 0
