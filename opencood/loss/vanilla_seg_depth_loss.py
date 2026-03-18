# -*- coding: utf-8 -*-
# Author: Jiageng Wen <jiageng_wen@tongji.edu.cn>
# License: MIT License

import torch
import torch.nn as nn
import torch.nn.functional as F


class _BaseVanillaSegLoss(nn.Module):
    def __init__(self, args):
        super(_BaseVanillaSegLoss, self).__init__()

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


class VanillaSegDepthLoss(_BaseVanillaSegLoss):
    def __init__(self, args):
        super().__init__(args)

        self.depth = args['depth']
        self.depth_weight = self.depth['weight']
        self.smooth_target = bool(self.depth.get('smooth_target', False))
        self.use_fg_mask = bool(self.depth.get('use_fg_mask', False))
        self.fg_weight = 3.25
        self.bg_weight = 0.25
        if self.smooth_target:
            self.depth_loss_func = FocalLoss(
                alpha=0.25, gamma=2.0, reduction='none', smooth_target=True
            )
        else:
            self.depth_loss_func = FocalLoss(alpha=0.25, gamma=2.0, reduction='none')

    def forward(self, output_dict, gt_dict, suffix=''):
        total_loss = super().forward(output_dict, gt_dict)
        all_depth_loss = 0.0
        depth_items_list = [x for x in output_dict.keys() if x.startswith(f"depth_items{suffix}")]

        for depth_item_name in depth_items_list:
            depth_item = output_dict[depth_item_name]
            depth_logit, depth_gt_indices = depth_item[0], depth_item[1]
            depth_loss = self.depth_loss_func(depth_logit, depth_gt_indices)

            if self.use_fg_mask:
                fg_mask = depth_item[-1]
                weight_mask = (fg_mask > 0) * self.fg_weight + (fg_mask == 0) * self.bg_weight
                depth_loss = depth_loss * weight_mask

            depth_loss = depth_loss.mean() * self.depth_weight
            all_depth_loss += depth_loss

        self.loss_dict['depth_loss'] = all_depth_loss
        total_loss = total_loss + all_depth_loss
        return total_loss

    def logging(self, epoch, batch_id, batch_len, writer, pbar=None):
        total_loss = self.loss_dict['total_loss']
        static_loss = self.loss_dict['static_loss']
        dynamic_loss = self.loss_dict['dynamic_loss']
        depth_loss = self.loss_dict.get('depth_loss', 0)

        msg = (
            "[epoch %d][%d/%d], || Loss: %.4f || static Loss: %.4f || Dynamic Loss: %.4f || depth Loss: %.4f"
            % (
                epoch,
                batch_id + 1,
                batch_len,
                total_loss.item(),
                static_loss.item(),
                dynamic_loss.item(),
                depth_loss if isinstance(depth_loss, (int, float)) else depth_loss.item(),
            )
        )

        if pbar is None:
            print(msg)
        else:
            pbar.set_description(msg)

        writer.add_scalar('Static_loss', static_loss.item(), epoch * batch_len + batch_id)
        writer.add_scalar('Dynamic_loss', dynamic_loss.item(), epoch * batch_len + batch_id)
        writer.add_scalar(
            'Depth_loss',
            depth_loss if isinstance(depth_loss, (int, float)) else depth_loss.item(),
            epoch * batch_len + batch_id,
        )


class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.0, reduction='none', smooth_target=False, eps=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.smooth_target = smooth_target
        self.eps = eps
        if self.smooth_target:
            self.smooth_kernel = nn.Conv1d(
                in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.smooth_kernel.weight = torch.nn.Parameter(
                torch.tensor([[[0.2, 0.9, 0.2]]]), requires_grad=False
            )

    def forward(self, input, target):
        input_soft = input.softmax(1)
        log_input_soft = input.log_softmax(1)

        num_classes = input.shape[1]
        if self.smooth_target:
            target_one_hot = F.one_hot(target, num_classes=num_classes).to(input).view(-1, num_classes)
            if self.smooth_kernel.weight.device != input.device:
                self.smooth_kernel = self.smooth_kernel.to(input.device)
            target_one_hot = self.smooth_kernel(target_one_hot.float().unsqueeze(1)).squeeze(1)
            target_one_hot = target_one_hot.view(*target.shape, num_classes).permute(0, 3, 1, 2)
        else:
            target_one_hot = F.one_hot(target, num_classes=num_classes).to(input).permute(0, 3, 1, 2)

        weight = torch.pow(1.0 - input_soft, self.gamma)
        focal = -self.alpha * weight * log_input_soft
        loss_tmp = torch.einsum('bc...,bc...->b...', (target_one_hot, focal))

        if self.reduction == 'none':
            return loss_tmp
        if self.reduction == 'mean':
            return torch.mean(loss_tmp)
        if self.reduction == 'sum':
            return torch.sum(loss_tmp)
        raise NotImplementedError(f"Invalid reduction mode: {self.reduction}")
