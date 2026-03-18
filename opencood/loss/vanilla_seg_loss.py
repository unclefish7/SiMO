# -*- coding: utf-8 -*-
# Author: Xiangbo Gao <xiangbogaobarry@gmail.com>
# License: MIT License

import torch
import torch.nn as nn
import torch.nn.functional as F


class VanillaSegLoss(nn.Module):
    def __init__(self, args):
        super(VanillaSegLoss, self).__init__()

        self.d_weights = args['d_weights']
        self.s_weights = args['s_weights']
        self.l_weights = 50 if 'l_weights' not in args else args['l_weights']

        self.d_coe = args['d_coe']
        self.s_coe = args['s_coe']
        self.target = args['target']

        self.loss_dict = {}

    def _build_weight(self, values, device):
        return torch.tensor(values, device=device, dtype=torch.float32)

    def forward(self, output_dict, gt_dict):
        static_pred = output_dict['static_seg']
        dynamic_pred = output_dict['dynamic_seg']

        static_loss = torch.tensor(0.0, device=static_pred.device)
        dynamic_loss = torch.tensor(0.0, device=dynamic_pred.device)

        static_gt = gt_dict['static_bev']
        dynamic_gt = gt_dict['dynamic_bev']

        # Seg heads may output lower-resolution logits than BEV labels.
        # Resize logits to GT resolution before CE.
        if static_pred.shape[-2:] != static_gt.shape[-2:]:
            static_pred = F.interpolate(
                static_pred,
                size=static_gt.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
        if dynamic_pred.shape[-2:] != dynamic_gt.shape[-2:]:
            dynamic_pred = F.interpolate(
                dynamic_pred,
                size=dynamic_gt.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )

        if self.target in ['static', 'both']:
            static_ce = nn.CrossEntropyLoss(
                weight=self._build_weight([1.0, self.s_weights, self.l_weights], static_pred.device)
            )
            static_loss = static_ce(static_pred, static_gt)

        if self.target in ['dynamic', 'both']:
            dynamic_ce = nn.CrossEntropyLoss(
                weight=self._build_weight([1.0, self.d_weights], dynamic_pred.device)
            )
            dynamic_loss = dynamic_ce(dynamic_pred, dynamic_gt)

        total_loss = self.s_coe * static_loss + self.d_coe * dynamic_loss
        self.loss_dict.update(
            {
                'total_loss': total_loss,
                'static_loss': static_loss,
                'dynamic_loss': dynamic_loss,
            }
        )

        return total_loss

    def logging(self, epoch, batch_id, batch_len, writer, pbar=None):
        total_loss = self.loss_dict['total_loss']
        static_loss = self.loss_dict['static_loss']
        dynamic_loss = self.loss_dict['dynamic_loss']

        msg = (
            "[epoch %d][%d/%d], || Loss: %.4f || static Loss: %.4f || Dynamic Loss: %.4f"
            % (
                epoch,
                batch_id + 1,
                batch_len,
                total_loss.item(),
                static_loss.item(),
                dynamic_loss.item(),
            )
        )

        if pbar is None:
            print(msg)
        else:
            pbar.set_description(msg)

        writer.add_scalar('Static_loss', static_loss.item(), epoch * batch_len + batch_id)
        writer.add_scalar('Dynamic_loss', dynamic_loss.item(), epoch * batch_len + batch_id)
