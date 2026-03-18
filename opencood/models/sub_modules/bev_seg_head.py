# -*- coding: utf-8 -*-
# Author: Xiangbo Gao <xiangbogaobarry@gmail.com>
# License: MIT License

"""
Segmentation head for BEV understanding.
"""

import torch
import torch.nn as nn


class BevSegHead(nn.Module):
    def __init__(self, target, input_dim, output_class_dynamic=2, output_class_static=3):
        super(BevSegHead, self).__init__()
        self.target = target
        if self.target == 'dynamic':
            self.dynamic_head = nn.Conv2d(
                input_dim, output_class_dynamic, kernel_size=3, padding=1
            )
        if self.target == 'static':
            self.static_head = nn.Conv2d(
                input_dim, output_class_static, kernel_size=3, padding=1
            )
        else:
            self.dynamic_head = nn.Conv2d(
                input_dim, output_class_dynamic, kernel_size=3, padding=1
            )
            self.static_head = nn.Conv2d(
                input_dim, output_class_static, kernel_size=3, padding=1
            )

    def forward(self, x):
        if self.target == 'dynamic':
            dynamic_map = self.dynamic_head(x)
            static_map = torch.zeros_like(dynamic_map, device=dynamic_map.device)
        elif self.target == 'static':
            static_map = self.static_head(x)
            dynamic_map = torch.zeros_like(static_map, device=static_map.device)
        else:
            dynamic_map = self.dynamic_head(x)
            static_map = self.static_head(x)

        return {'static_seg': static_map, 'dynamic_seg': dynamic_map}
