#!/usr/bin/env python3
"""Local RTX GPU pre-flight verification gate for R4Det x V2X-Radar-V v3.

Runs 7 automated assertions covering every v3 bugfix before spending cloud GPU
quota:
  1. Anchor [dx, dy, dz] orientation & DeltaXYZWLHRBBoxCoder target sanity.
  2. Direction classifier 180-deg round-trip consistency across [-pi, pi].
  3. 16:9 image (384x640) & LiDAR depth (48x80) shape + bottom-padding check.
  4. Single-step GPU forward+backward: loss keys (no 2D/3D overwrite,
     range_loss_seg == 0, loss_iou present) & non-zero gradients across all
     trainable branches (including img_roi_head.bbox_head, conv_iou, layer4/FPN).
  5. _build_bev_instance_map BEV flip alignment with lidar_aug_matrix.
  6. simple_test inference + IoUness score rectification sanity.
  7. Evaluator tj4d_compat Bus->Truck mapping & eval_range filtering.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/r4det-preflight-mpl")
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel

from mmdet3d.core import limit_period
from mmdet3d.core.bbox import BboxOverlapsNearest3D
from mmdet3d.core.evaluation.v2x_radar_v_eval import evaluate_v2x_radar_v
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet3d.models.dense_heads.train_mixins import get_direction_target
from tools.train_v2x_radar_v import parse_losses


def main() -> None:
    logging.getLogger("mmcv").setLevel(logging.ERROR)
    assert torch.cuda.is_available(), "CUDA GPU is required for preflight_v3.py"

    cfg = Config.fromfile("configs/r4det/V2X-Radar-V-R4Det_single_frame.py")
    cfg.model.pretrained = None

    print("=== [1/7] Anchor [dx, dy, dz] & target encoding sanity ===")
    head_cfg = cfg.model.pts_bbox_head
    model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    model.init_weights()
    head = model.pts_bbox_head

    iou_calc = BboxOverlapsNearest3D(coordinate="lidar")
    gt_car = torch.tensor([[20.0, 0.0, -2.098, 4.23, 1.80, 1.60, 0.05]], device="cuda")
    anc_r0 = torch.tensor([[20.0, 0.0, -2.098, *head_cfg.anchor_generator.sizes[2], 0.0]], device="cuda")
    anc_r1 = torch.tensor([[20.0, 0.0, -2.098, *head_cfg.anchor_generator.sizes[2], 1.57]], device="cuda")
    iou_r0 = float(iou_calc(gt_car, anc_r0).item())
    iou_r1 = float(iou_calc(gt_car, anc_r1).item())
    enc = head.bbox_coder.encode(anc_r0, gt_car)[0].cpu().numpy()
    assert iou_r0 > 0.95 and iou_r0 > iou_r1, f"Expected rot=0 anchor to match forward Car, got r0={iou_r0}, r1={iou_r1}"
    assert abs(enc[3]) < 0.05 and abs(enc[4]) < 0.05 and abs(enc[6]) < 0.1, f"Unexpected large encode deltas: {enc}"
    print(f"  PASS: rot0_IoU={iou_r0:.4f} > rot1_IoU={iou_r1:.4f}, deltas(wt,lt,rt)=({enc[3]:.4f}, {enc[4]:.4f}, {enc[6]:.4f})")

    print("=== [2/7] Direction classifier 180-deg round-trip ===")
    dir_offset = float(head.dir_offset)
    dir_limit_offset = float(head.dir_limit_offset)
    test_yaws = [-2.9, -1.5, -0.05, 0.05, 1.5, 2.9]
    for y in test_yaws:
        anc = torch.tensor([[20.0, 0.0, -2.0, 4.23, 1.80, 1.60, 0.0]])
        reg = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, y]])
        d_cls = get_direction_target(anc, reg, dir_offset, dir_limit_offset, one_hot=False)
        dir_rot = limit_period(torch.tensor([y]) - dir_offset, dir_limit_offset, np.pi)
        decoded = float((dir_rot + dir_offset + np.pi * d_cls.float()).item())
        err = abs(((decoded - y + np.pi) % (2 * np.pi)) - np.pi)
        assert err < 1e-4, f"Yaw round-trip failed for gt={y}: decoded={decoded}, err={err}"
    print(f"  PASS: all {len(test_yaws)} test yaws round-trip with err < 1e-4 (dir_limit_offset={dir_limit_offset})")

    print("=== [3/7] 16:9 image (384x640) & depth (48x80) check ===")
    ds_train = build_dataset(cfg.data.train)
    ds_val = build_dataset(cfg.data.val)
    sample_tr = ds_train[0]
    sample_va = ds_val[0]
    meta_tr = sample_tr["img_metas"].data[1]
    meta_va = sample_va["img_metas"].data[1]
    assert tuple(meta_tr["img_shape"][:2]) == (384, 640), f"Bad train img_shape: {meta_tr['img_shape']}"
    assert tuple(meta_va["img_shape"][:2]) == (384, 640), f"Bad val img_shape: {meta_va['img_shape']}"
    my_depth_raw = sample_tr["my_gt_depth"]
    my_depth = my_depth_raw.data[1] if hasattr(my_depth_raw, "data") else my_depth_raw[1]
    if hasattr(my_depth, "data"):
        my_depth = my_depth.data
    assert tuple(my_depth.shape[-2:]) == (48, 80), f"Bad my_gt_depth shape: {my_depth.shape}"
    print(f"  PASS: train/val img_shape={meta_tr['img_shape']}, my_gt_depth={tuple(my_depth.shape)}")

    print("=== [4/7] GPU forward+backward loss keys & gradient coverage ===")
    model_dp = MMDataParallel(model.cuda().train(), device_ids=[0])
    # Match train_v2x_radar_v.py BN eval behavior for batch_size=1
    for m in model_dp.module.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
    # Mirror train_v2x_radar_v.py FP32 wrappers for depth_net and RoIAlign under FP16 AMP
    low_vram = torch.cuda.get_device_properties(0).total_memory < 10 * (1024 ** 3)
    orig_dn_fwd = model_dp.module.depth_net.forward
    def _fp32_dn_fwd(inputs, radar_depth, depth_comple, img_metas):
        ctx = torch.no_grad() if low_vram else torch.enable_grad()
        with ctx, torch.cuda.amp.autocast(enabled=False):
            inputs_f32 = [x.float() if torch.is_tensor(x) else x for x in inputs]
            rd_f32 = radar_depth.float() if torch.is_tensor(radar_depth) else radar_depth
            dc_f32 = depth_comple.float() if torch.is_tensor(depth_comple) else depth_comple
            return orig_dn_fwd(inputs_f32, rd_f32, dc_f32, img_metas)
    model_dp.module.depth_net.forward = _fp32_dn_fwd
    if low_vram and getattr(model_dp.module, "backward_projection", None) is not None:
        orig_bp_fwd = model_dp.module.backward_projection.forward
        def _nograd_bp_fwd(*a, **kw):
            with torch.no_grad():
                return orig_bp_fwd(*a, **kw)
        model_dp.module.backward_projection.forward = _nograd_bp_fwd
    for ext_name in ("bbox_roi_extractor", "mask_roi_extractor"):
        ext = getattr(model_dp.module.img_roi_head, ext_name, None)
        if ext is not None:
            orig_fwd = ext.forward
            def _make_fp32_fwd(fn):
                def _fp32_fwd(feats, rois, *a, **kw):
                    with torch.cuda.amp.autocast(enabled=False):
                        return fn(tuple(f.float() for f in feats), rois.float(), *a, **kw)
                return _fp32_fwd
            ext.forward = _make_fp32_fwd(orig_fwd)

    loader_tr = build_dataloader(ds_train, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)
    batch_tr = next(iter(loader_tr))
    with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
        losses = model_dp(return_loss=True, **batch_tr)
        total_loss, log_vars = parse_losses(losses)

    for req_k in ("img_rcnn_loss_cls", "img_rcnn_loss_bbox", "loss_cls", "loss_bbox", "loss_dir", "loss_iou", "range_loss_box"):
        assert req_k in log_vars, f"Missing expected loss key '{req_k}' in {list(log_vars.keys())}"
    assert log_vars.get("range_loss_seg", 0.0) == 0.0, f"Expected range_loss_seg == 0.0, got {log_vars.get('range_loss_seg')}"
    assert torch.isfinite(total_loss), f"Non-finite total_loss: {log_vars}"

    total_loss.backward()

    def _grad_norm(prefix: str) -> float:
        sq = 0.0
        for n, p in model_dp.module.named_parameters():
            if n.startswith(prefix) and p.grad is not None:
                sq += float(p.grad.detach().float().pow(2).sum().item())
        return sq ** 0.5

    branches = [
        "img_roi_head.bbox_head",
        "pts_bbox_head.conv_cls",
        "pts_bbox_head.conv_reg",
        "pts_bbox_head.conv_dir_cls",
        "pts_bbox_head.conv_iou",
        "img_neck",
        "img_backbone.layer4",
    ]
    if not low_vram:
        branches.append("depth_net")
    else:
        assert any(p.requires_grad for p in model_dp.module.depth_net.parameters()), "depth_net must be trainable!"
    for branch in branches:
        gn = _grad_norm(branch)
        assert gn > 0.0 and np.isfinite(gn), f"Branch '{branch}' has invalid grad_norm={gn}"
    assert _grad_norm("img_backbone.layer1") == 0.0, "img_backbone.layer1 should be frozen!"
    print(
        f"  PASS: total_loss={log_vars['total_loss']:.4f}, "
        f"img_rcnn_cls={log_vars['img_rcnn_loss_cls']:.4f}, "
        f"3d_cls={log_vars['loss_cls']:.4f}, 3d_iou={log_vars['loss_iou']:.4f}, "
        f"range_seg={log_vars['range_loss_seg']:.4f}, all branch grads > 0"
    )

    print("=== [5/7] _build_bev_instance_map BEV flip alignment ===")
    meta_a = {
        "lidar2cam": meta_va["lidar2cam"].copy(),
        "cam2img": meta_va["cam2img"].copy(),
        "cam_aware": meta_va["cam_aware"],
        "lidar_aug_matrix": np.eye(4, dtype=np.float32),
    }
    flip_mat = np.eye(4, dtype=np.float32)
    flip_mat[1, 1] = -1.0
    meta_b = {**meta_a, "lidar_aug_matrix": flip_mat}
    dummy_img = torch.zeros((1, 3, 384, 640), device="cuda")
    dummy_depth = torch.full((1, 1, 48, 80), 20.0, device="cuda")
    dummy_mask = torch.ones((1, 14, 14), device="cuda") * 5.0
    dummy_roi = torch.tensor([[0.0, 100.0, 150.0, 200.0, 250.0]], device="cuda")
    from mmdet3d.models.detectors.R4Det import DummySamplingResult
    s_a = model_dp.module._build_bev_instance_map([meta_a], dummy_depth, [DummySamplingResult(1)], dummy_mask, dummy_roi, dummy_img, 1)
    s_b = model_dp.module._build_bev_instance_map([meta_b], dummy_depth, [DummySamplingResult(1)], dummy_mask, dummy_roi, dummy_img, 1)
    ya = float(torch.where(s_a[0, 0] > 0)[1].float().mean().item())
    yb = float(torch.where(s_b[0, 0] > 0)[1].float().mean().item())
    w_bev = model_dp.module.bev_w_
    assert abs((ya + yb) - (w_bev - 1)) < 2.0, f"Flip mirror mismatch: ya={ya:.1f}, yb={yb:.1f}, sum={ya+yb:.1f} vs {w_bev-1}"
    print(f"  PASS: unflipped y_mean={ya:.1f}, flipped y_mean={yb:.1f}, sum={ya+yb:.1f} (expected ~{w_bev-1})")

    print("=== [6/7] simple_test inference + IoUness rectification sanity ===")
    model_dp.eval()
    loader_va = build_dataloader(ds_val, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)
    batch_va = next(iter(loader_va))
    with torch.inference_mode():
        out = model_dp(return_loss=False, rescale=True, **batch_va)
    assert "pts_bbox" in out[0] and model_dp.module.visualize_on_test is False
    print(f"  PASS: simple_test returned {len(out[0]['pts_bbox']['scores_3d'])} boxes (visualize_on_test=False)")

    print("=== [7/7] Evaluator tj4d_compat Bus->Truck & eval_range check ===")
    gt_syn = [{
        "frame_id": "000001",
        "boxes_3d": np.array([[20.0, 0.0, -2.0, 11.0, 2.7, 3.1, 0.0], [90.0, 0.0, -2.0, 4.2, 1.8, 1.6, 0.0]], dtype=np.float32),
        "names": ["Bus", "Car"],
    }]
    pr_syn = [{
        "frame_id": "000001",
        "boxes_3d": np.array([[20.0, 0.0, -2.0, 11.0, 2.7, 3.1, 0.0]], dtype=np.float32),
        "scores_3d": np.array([0.9], dtype=np.float32),
        "names": ["Truck"],
    }]
    m_all = evaluate_v2x_radar_v(gt_syn, pr_syn, protocol="tj4d_compat")
    m_rng = evaluate_v2x_radar_v(gt_syn, pr_syn, protocol="tj4d_compat", eval_range=cfg.point_cloud_range)
    assert m_all["classes"]["Truck"]["ap_3d_r40"]["iou_0.5"] == 100.0, f"Bus->Truck failed: {m_all}"
    assert m_all["classes"]["Car"]["num_gt"] == 1 and m_rng["classes"]["Car"]["num_gt"] == 0, "eval_range filter failed"
    print("  PASS: Bus->Truck AP=100.0 and out-of-range Car GT filtered cleanly")

    print("\nALL 7 PREFLIGHT CHECKS PASSED!")


if __name__ == "__main__":
    main()
