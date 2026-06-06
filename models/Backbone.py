import torch.nn as nn
import torch
from .i3d import I3D
import logging

class I3D_backbone(nn.Module):
    def __init__(self, I3D_class):
        super(I3D_backbone, self).__init__()
        print('Using I3D backbone')
        self.backbone = I3D(num_classes = I3D_class, modality = 'rgb', dropout_prob = 0.5)
        
    def load_pretrain(self, I3D_ckpt_path):
        self.backbone.load_state_dict(torch.load(I3D_ckpt_path))
        print('loading ckpt done')

    def get_feature_dim(self):
        return self.backbone.get_logits_dim()

    def forward(self, target, exemplar, is_train, label, theta):
        total_video = torch.cat((target, exemplar), 0)  # 2N, C, T, H, W

        B, C, T, H, W = total_video.shape
        clip_len = 16

        # 安全起点（避免越界）
        max_start = max(1, T - clip_len)
        start_idx = [i for i in [0, 10, 20, 30, 40, 50, 60, 70, 80, 86] if i < max_start]

        # 如果视频太短，强制 fallback
        if len(start_idx) == 0:
            start_idx = [0]

        video_pack = []
        for i in start_idx:
            clip = total_video[:, :, i:i + clip_len]

            # 不足16帧就padding
            if clip.shape[2] < clip_len:
                pad = clip[:, :, -1:].repeat(1, 1, clip_len - clip.shape[2], 1, 1)
                clip = torch.cat([clip, pad], dim=2)

            video_pack.append(clip)

        video_pack = torch.cat(video_pack, dim=0)

        total_feature = self.backbone(video_pack) \
            .reshape(len(start_idx), len(total_video), -1) \
            .transpose(0, 1)

        total_feature = total_feature.mean(1)

        feature_1 = total_feature[:total_feature.shape[0] // 2]
        feature_2 = total_feature[total_feature.shape[0] // 2:]

        if is_train:
            return (
                torch.cat((feature_1, feature_2, label[0] / theta), 1),
                torch.cat((feature_2, feature_1, label[1] / theta), 1)
            )
        else:
            return torch.cat((feature_2, feature_1, label[0] / theta), 1)