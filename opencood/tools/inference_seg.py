# -*- coding: utf-8 -*-
# Segmentation-only inference utility for SiMO.

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools import inference_utils, train_utils


def test_parser():
    parser = argparse.ArgumentParser(description='Segmentation inference')
    parser.add_argument('--model_dir', type=str, required=True, help='Continued training path')
    parser.add_argument(
        '--fusion_method',
        type=str,
        default='intermediate',
        help='no, no_w_uncertainty, late, early, intermediate or single',
    )
    parser.add_argument('--note', default='', type=str, help='suffix in output filename')
    return parser.parse_args()


def calc_iou_per_class(pred_map, gt_map, num_classes):
    ious = []
    for c in range(num_classes):
        inter = np.logical_and(pred_map == c, gt_map == c).sum()
        union = np.logical_or(pred_map == c, gt_map == c).sum()
        if union == 0:
            ious.append(1.0)
        else:
            ious.append(float(inter) / float(union))
    return ious


def run_inference(batch_data, model, dataset, fusion_method):
    if fusion_method == 'late':
        return inference_utils.inference_late_fusion(batch_data, model, dataset)
    if fusion_method == 'early':
        return inference_utils.inference_early_fusion(batch_data, model, dataset)
    if fusion_method == 'intermediate':
        return inference_utils.inference_intermediate_fusion(batch_data, model, dataset)
    if fusion_method == 'no':
        return inference_utils.inference_no_fusion(batch_data, model, dataset)
    if fusion_method == 'no_w_uncertainty':
        return inference_utils.inference_no_fusion_w_uncertainty(batch_data, model, dataset)
    if fusion_method == 'single':
        return inference_utils.inference_no_fusion(batch_data, model, dataset, single_gt=True)
    raise NotImplementedError(
        'Only single, no, no_w_uncertainty, early, late and intermediate fusion is supported.'
    )


def main():
    opt = test_parser()
    assert opt.fusion_method in ['late', 'early', 'intermediate', 'no', 'no_w_uncertainty', 'single']

    hypes = yaml_utils.load_yaml(None, opt)
    hypes['validate_dir'] = hypes['test_dir']

    print('Creating Model')
    model = train_utils.create_model(hypes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('Loading Model from checkpoint')
    resume_epoch, model = train_utils.load_saved_model(opt.model_dir, model)
    print(f'resume from {resume_epoch} epoch.')

    if torch.cuda.is_available():
        model.cuda()
    model.eval()

    print('Dataset Building')
    opencood_dataset = build_dataset(hypes, visualize=False, train=False)
    data_loader = DataLoader(
        opencood_dataset,
        batch_size=1,
        num_workers=4,
        collate_fn=opencood_dataset.collate_batch_test,
        shuffle=False,
        pin_memory=False,
        drop_last=False,
    )

    static_ious = []
    dynamic_ious = []

    for i, batch_data in enumerate(data_loader):
        if batch_data is None:
            continue
        with torch.no_grad():
            batch_data = train_utils.to_device(batch_data, device)
            infer_result = run_inference(batch_data, model, opencood_dataset, opt.fusion_method)

            pred = infer_result.get('pred_box_tensor', None)
            gt = infer_result.get('gt_box_tensor', None)
            if not isinstance(pred, dict) or not isinstance(gt, dict):
                raise RuntimeError(
                    'Current result is not segmentation format. '\
                    'Please use a segmentation config with CameraBevPostprocessor and seg head.'
                )

            pred_static = pred['static_map'].detach().cpu().numpy()
            pred_dynamic = pred['dynamic_map'].detach().cpu().numpy()
            gt_static = gt['static_bev'].detach().cpu().numpy()
            gt_dynamic = gt['dynamic_bev'].detach().cpu().numpy()

            frame_static = []
            frame_dynamic = []
            for b in range(pred_static.shape[0]):
                frame_static.append(calc_iou_per_class(pred_static[b], gt_static[b], num_classes=3))
                frame_dynamic.append(calc_iou_per_class(pred_dynamic[b], gt_dynamic[b], num_classes=2))

            frame_static = np.array(frame_static, dtype=np.float32)
            frame_dynamic = np.array(frame_dynamic, dtype=np.float32)
            static_ious.append(frame_static.mean(axis=0).tolist())
            dynamic_ious.append(frame_dynamic.mean(axis=0).tolist())

            print(
                f"frame {i}: static mIoU={frame_static.mean():.4f}, dynamic mIoU={frame_dynamic.mean():.4f}"
            )

    static_ious_np = np.array(static_ious, dtype=np.float32)
    dynamic_ious_np = np.array(dynamic_ious, dtype=np.float32)

    static_mean_per_class = static_ious_np.mean(axis=0).tolist() if len(static_ious_np) else []
    dynamic_mean_per_class = dynamic_ious_np.mean(axis=0).tolist() if len(dynamic_ious_np) else []

    final_result = {
        'static_iou_per_class': static_mean_per_class,
        'dynamic_iou_per_class': dynamic_mean_per_class,
        'static_miou': float(np.mean(static_mean_per_class)) if static_mean_per_class else 0.0,
        'dynamic_miou': float(np.mean(dynamic_mean_per_class)) if dynamic_mean_per_class else 0.0,
        'frame_count': int(len(static_ious)),
    }

    print('\n===== FINAL SEGMENTATION RESULTS =====')
    print(f"static mIoU: {final_result['static_miou']:.4f}")
    print(f"dynamic mIoU: {final_result['dynamic_miou']:.4f}")
    print(f"static IoU per class [bg, road, lane]: {final_result['static_iou_per_class']}")
    print(f"dynamic IoU per class [bg, vehicle]: {final_result['dynamic_iou_per_class']}")

    infer_info = opt.fusion_method + (f"_{opt.note}" if opt.note else '') + f"_epoch{resume_epoch}"
    save_path = os.path.join(opt.model_dir, f'segmentation_results_{infer_info}.json')
    with open(save_path, 'w') as f:
        json.dump(final_result, f, indent=2)
    print(f'Saved to {save_path}')


if __name__ == '__main__':
    main()
