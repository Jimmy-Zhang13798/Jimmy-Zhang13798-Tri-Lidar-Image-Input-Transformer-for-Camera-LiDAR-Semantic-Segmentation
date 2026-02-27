import numpy as np
import torch
import torch.nn as nn
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class Read_ignore(nn.Module):
    # 忽略 CLS token， [CLS, patch1, patch2, ..., patch196] 变成 [patch1, patch2, ..., patch196]
    def __init__(self, start_index=1):
        super(Read_ignore, self).__init__()
        self.start_index = start_index

    def forward(self, x):
        return x[:, self.start_index:]


class Read_add(nn.Module):
    # 把 CLS token 当作“全局信息”，加到每个 patch token 上， [CLS, patch1, patch2, ..., patch196] 变成 [patch1+CLS, patch2+CLS, ..., patch196+CLS]
    def __init__(self, start_index=1):
        super(Read_add, self).__init__()
        self.start_index = start_index

    def forward(self, x):
        if self.start_index == 2:
            readout = (x[:, 0] + x[:, 1]) / 2
        else:
            readout = x[:, 0]
        return x[:, self.start_index :] + readout.unsqueeze(1)


class Read_projection(nn.Module):
    # 把每个 patch token 和 CLS token 拼接，再用线性层投影回 D 维。 [CLS, patch1, patch2, ..., patch196] 变成 [f(CLS, patch1), f(CLS, patch2), ..., f(CLS, patch196)]
    def __init__(self, in_features, start_index=1):
        super(Read_projection, self).__init__()
        self.start_index = start_index
        self.project = nn.Sequential(nn.Linear(2 * in_features, in_features), nn.GELU())

    def forward(self, x):
        readout = x[:, 0].unsqueeze(1).expand_as(x[:, self.start_index :])
        features = torch.cat((x[:, self.start_index :], readout), -1)
        return self.project(features)


class MyConvTranspose2d(nn.Module):
    # 这个类是为了在 Reassemble 中实现可变输出尺寸的转置卷积，因为 nn.ConvTranspose2d 的输出尺寸只能通过输入尺寸和卷积参数计算得到，不能直接指定。
    # PyTorch 的 ConvTranspose2d.forward() 是支持 output_size 参数的， 但 nn.ConvTranspose2d 本身并没有提供一个方便的机制去固定这个值。
    # 这会让 PyTorch 在内部自动计算合适的 output_padding，从而精确得到目标尺寸。
    def __init__(self, conv, output_size):
        super(MyConvTranspose2d, self).__init__()
        self.output_size = output_size
        self.conv = conv

    def forward(self, x):
        x = self.conv(x, output_size=self.output_size)
        return x


class Resample(nn.Module):
    def __init__(self, p, s, h, emb_dim, resample_dim):
        super(Resample, self).__init__()
        assert (s in [4, 8, 16, 32]), "s must be in [0.5, 4, 8, 16, 32]"
        # 这是一个 1×1 卷积。作用，改变通道数，不改变空间尺寸
        self.conv1 = nn.Conv2d(emb_dim, resample_dim, kernel_size=1, stride=1, padding=0)

        if s == 4:# 空间尺寸放大 4 倍
            self.conv2 = nn.ConvTranspose2d(resample_dim,
                                resample_dim,
                                kernel_size=4,
                                stride=4,
                                padding=0,
                                bias=True,
                                dilation=1,
                                groups=1)
        elif s == 8:# 空间尺寸放大 2 倍
            self.conv2 = nn.ConvTranspose2d(resample_dim,
                                resample_dim,
                                kernel_size=2,
                                stride=2,
                                padding=0,
                                bias=True,
                                dilation=1,
                                groups=1)
        elif s == 16:# 将不同分辨率的输入特征图“对齐”到 $s=16$ 这一参考层级的尺寸
            self.conv2 = nn.Identity()
        else:# 即32空间尺寸缩小 1/2
            self.conv2 = nn.Conv2d(resample_dim, resample_dim, kernel_size=2,stride=2, padding=0, bias=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x




class Reassemble(nn.Module):
    def __init__(self, image_size, read, p, s, emb_dim, resample_dim):
        """
        p = patch size
        s = coefficient resample
        emb_dim <=> D (in the paper)
        resample_dim <=> ^D (in the paper)
        read : {"ignore", "add", "projection"}
        """
        super(Reassemble, self).__init__()
        channels, image_height, image_width = image_size

        #Read
        self.read = Read_ignore()
        if read == 'add':
            self.read = Read_add()
        elif read == 'projection':
            self.read = Read_projection(emb_dim)

        #Concat after read
        self.concat = Rearrange('b (h w) c -> b c h w',
                                c=emb_dim,
                                h=(image_height // p),
                                w=(image_width // p))

        #Projection + Resample
        self.resample = Resample(p, s, image_height, emb_dim, resample_dim)

    def forward(self, x):
        x = self.read(x)
        x = self.concat(x)
        x = self.resample(x)
        # 从 ViT token 输出 → 2D feature map，并把通道和分辨率统一
        return x
