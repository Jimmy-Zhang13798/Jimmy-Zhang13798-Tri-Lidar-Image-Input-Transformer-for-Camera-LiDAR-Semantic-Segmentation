import numpy as np
import torch
import torch.nn as nn
import timm
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

from clft.reassemble import Reassemble
from clft.fusion import Fusion
from clft.head import HeadDepth, HeadSeg

torch.manual_seed(0)


class CLFT(nn.Module):
    def __init__(self,
                 RGB_tensor_size=None,
                 XYZ_tensor_size=None,
                 patch_size=None,
                 emb_dim=None,
                 resample_dim=None,
                 read=None,
                 hooks=None,
                 reassemble_s=None,
                 nclasses=None,
                 type=None,
                 model_timm=None
                 # num_layers_encoder=24,
                 # transformer_dropout=0,
                 ):
        """
        Focus on Depth
        type : {"full", "depth", "segmentation"}
        image_size : (c, h, w)
        patch_size : *a square*
        emb_dim <=> D (in the paper)
        resample_dim <=> ^D (in the paper)
        read : {"ignore", "add", "projection"}
        """
        super().__init__()

        assert hooks is not None and reassemble_s is not None
        assert len(hooks) == len(reassemble_s), "hooks 和 reassemble_s 长度必须一致"

        self.transformer_encoder_rgb = timm.create_model(model_timm, pretrained=True)
        self.transformer_encoder_lidar = timm.create_model(model_timm, pretrained=True)

        assert hasattr(self.transformer_encoder_rgb, "blocks"), f"{model_timm} 没有 blocks"
        assert max(hooks) < len(self.transformer_encoder_rgb.blocks), "hooks 索引超过 blocks 数量"

        self.type_ = type

        # Register hooks
        self.activation_rgb = {}
        self.activation_lidar = {}
        self.hooks = hooks
        self._get_layers_from_hooks(self.hooks, self.transformer_encoder_rgb, self.activation_rgb)
        self._get_layers_from_hooks(self.hooks, self.transformer_encoder_lidar, self.activation_lidar)

        # Reassembles Fusion
        self.reassembles_RGB = []# 列表
        self.reassembles_XYZ = []
        self.fusions = []
        for s in reassemble_s:# 每个 hook 特征在 Reassemble 阶段的重采样系数 s；reassemble_s和hooks需要对应
            self.reassembles_RGB.append(Reassemble(RGB_tensor_size, read, patch_size, s, emb_dim, resample_dim))
            self.reassembles_XYZ.append(Reassemble(XYZ_tensor_size, read, patch_size, s, emb_dim, resample_dim))
            self.fusions.append(Fusion(resample_dim))
        # 转成 ModuleList：
        self.reassembles_RGB = nn.ModuleList(self.reassembles_RGB)
        self.reassembles_XYZ = nn.ModuleList(self.reassembles_XYZ)
        self.fusions = nn.ModuleList(self.fusions)

        #Head
        if self.type_ == "full":
            self.head_depth = HeadDepth(resample_dim)
            self.head_segmentation = HeadSeg(resample_dim, nclasses=nclasses)
        elif self.type_ == "depth":
            self.head_depth = HeadDepth(resample_dim)
            self.head_segmentation = None
        else:#我们的训练目标是语义分割，所以 type="segmentation"，也就是说我们只用到语义分割的 head，HeadSeg
            self.head_depth = None
            self.head_segmentation = HeadSeg(resample_dim, nclasses=nclasses)

    def load_state_dict(self, state_dict, strict=True):
        """Support loading legacy single-stream checkpoints.

        Old checkpoints use keys like "transformer_encoders.*". In dual-stream
        CLFT, these weights are copied to both RGB/LiDAR encoders.
        """
        has_old_prefix = any(k.startswith("transformer_encoders.") for k in state_dict.keys())
        has_new_prefix = any(
            k.startswith("transformer_encoder_rgb.") or k.startswith("transformer_encoder_lidar.")
            for k in state_dict.keys()
        )

        if has_old_prefix and not has_new_prefix:
            converted = {}
            prefix = "transformer_encoders."
            for k, v in state_dict.items():
                if k.startswith(prefix):
                    suffix = k[len(prefix):]
                    converted["transformer_encoder_rgb." + suffix] = v
                    converted["transformer_encoder_lidar." + suffix] = v
                else:
                    converted[k] = v
            state_dict = converted

        return super().load_state_dict(state_dict, strict=strict)

    def forward(self, rgb, lidar, modal='rgb'):
        self.activation_rgb.clear()
        self.activation_lidar.clear()

        if modal == 'rgb':
            _ = self.transformer_encoder_rgb(rgb)
        elif modal == 'lidar':
            _ = self.transformer_encoder_lidar(lidar)
        elif modal == 'cross_fusion':
            _ = self.transformer_encoder_rgb(rgb)
            _ = self.transformer_encoder_lidar(lidar)
        else:
            raise ValueError("modal must be one of ['rgb', 'lidar', 'cross_fusion']")

        previous_stage = None
        for i in range(len(self.fusions)-1, -1, -1):
            hook_to_take = 't' + str(self.hooks[i])
            if modal == 'rgb':
                rgb_feat = self.activation_rgb[hook_to_take]
                reassemble_result_RGB = self.reassembles_RGB[i](rgb_feat)
                reassemble_result_XYZ = torch.zeros_like(reassemble_result_RGB)
            elif modal == 'lidar':
                lidar_feat = self.activation_lidar[hook_to_take]
                reassemble_result_XYZ = self.reassembles_XYZ[i](lidar_feat)
                reassemble_result_RGB = torch.zeros_like(reassemble_result_XYZ)
            else:  # cross_fusion
                rgb_feat = self.activation_rgb[hook_to_take]
                lidar_feat = self.activation_lidar[hook_to_take]
                reassemble_result_RGB = self.reassembles_RGB[i](rgb_feat)
                reassemble_result_XYZ = self.reassembles_XYZ[i](lidar_feat)

            fusion_result = self.fusions[i](reassemble_result_RGB, reassemble_result_XYZ, previous_stage, modal)
            previous_stage = fusion_result
        out_depth = None
        out_segmentation = None
        if self.head_depth != None:
            out_depth = self.head_depth(previous_stage)
        if self.head_segmentation != None:
            out_segmentation = self.head_segmentation(previous_stage)
        return out_depth, out_segmentation




    def _get_layers_from_hooks(self, hooks, encoder, activation_store):
        """
        self.activation 是个 dict,用来存各层输出:
        activation_store = {
        't2': ...,
        't5': ...,
        ...
        }

        """

        def get_activation(name):
            def hook(model, input, output):
                activation_store[name] = output
            return hook
        for h in hooks:
            encoder.blocks[h].register_forward_hook(get_activation('t'+str(h)))
