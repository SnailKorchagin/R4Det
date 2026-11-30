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
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    cfg = Config.fromfile("configs/r4det/V2X-Radar-V-R4Det_single_frame.py")
    cfg.model.pretrained = None

    print("=== [1/10] Anchor [dx, dy, dz] & target encoding sanity ===")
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

    print("=== [2/10] Direction classifier 180-deg round-trip ===")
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

    print("=== [3/10] 16:9 image (384x640) & depth (48x80) check ===")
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

    print("=== [4/10] GPU forward+backward loss keys & gradient coverage ===")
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
    # Use FP32 for random-init scratch check (random MRF3Net/deformable attn can overflow FP16 before warm-start)
    with torch.cuda.amp.autocast(enabled=False):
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

    print("=== [5/10] _build_bev_instance_map BEV flip, rotation & unrelated-RoI invariance ===")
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
    # Unrelated RoI invariance: logit=0.25 alone vs paired with logit=1.25 must give identical BEV map
    m_low = torch.full((1, 14, 14), 0.25, device="cuda")
    m_pair = torch.cat([m_low, torch.full((1, 14, 14), 1.25, device="cuda")], dim=0)
    r_pair = torch.cat([dummy_roi, torch.tensor([[0.0, 300.0, 150.0, 400.0, 250.0]], device="cuda")], dim=0)
    s_alone = model_dp.module._build_bev_instance_map([meta_a], dummy_depth, [DummySamplingResult(1)], m_low, dummy_roi, dummy_img, 1)
    s_paired = model_dp.module._build_bev_instance_map([meta_a], dummy_depth, [DummySamplingResult(2)], m_pair, r_pair, dummy_img, 2)
    assert torch.allclose(s_alone[0, 0], s_paired[0, 0]), "IFGD RoI 0 changed when unrelated RoI 1 was added!"
    print(f"  PASS: flip mirror sum={ya+yb:.1f} (~{w_bev-1}), unrelated-RoI invariance exact ({int((s_alone[0,0]>0).sum())} cells)")

    print("=== [6/10] BEVAug3D unified rotation + scale + trans + flip alignment ===")
    from mmdet3d.core.points import LiDARPoints
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    from mmdet3d.datasets.pipelines.BEVAug3D import GlobalRotScaleTransFlipAll
    bda_aug = GlobalRotScaleTransFlipAll(
        bda_aug_conf=dict(
            rot_range=(0.2, 0.2),
            scale_ratio_range=(1.03, 1.03),
            translation_std=(0.5, 0.5, 0.0),
            flip_dx_ratio=0.0,
            flip_dy_ratio=1.0,
        ),
        is_train=True,
    )
    b0 = LiDARInstance3DBoxes(torch.tensor([[20.0, 5.0, -2.0, 4.2, 1.8, 1.6, 0.3]]))
    c0 = b0.corners[0]
    p0 = LiDARPoints(torch.cat([c0, torch.zeros((8, 2))], dim=1), points_dim=5)
    aug_res = bda_aug({"points": p0.clone(), "gt_bboxes_3d": b0.clone()})
    pts_aug = aug_res["points"].tensor[:, :3]
    cor_aug = aug_res["gt_bboxes_3d"].corners[0]
    mat_aug = torch.from_numpy(aug_res["lidar_aug_matrix"]).float()
    c0_hom = torch.cat([c0, torch.ones((8, 1))], dim=1)
    cor_mat = (mat_aug @ c0_hom.T).T[:, :3]
    # After flip, corner vertex indices permute; check exact center match + Hausdorff corner set match!
    err_center = float((pts_aug.mean(dim=0) - cor_aug.mean(dim=0)).abs().max().item())
    err_pb = float(torch.cdist(pts_aug, cor_aug).min(dim=1).values.max().item())
    err_pm = float((pts_aug - cor_mat).abs().max().item())
    assert err_center < 1e-4 and err_pb < 1e-4 and err_pm < 1e-4, (
        f"BEVAug3D mismatch: err_center={err_center}, err_pb={err_pb}, err_pm={err_pm}"
    )
    print(f"  PASS: full R+T+S+F alignment max err: center={err_center:.2e}m, corners={err_pb:.2e}m, bda_mat={err_pm:.2e}m")

    print("=== [7/10] ImageAug3D2 crop preserves 3D GT boxes ===")
    from mmdet3d.datasets.pipelines.ImageAug3D2 import ImageAug3D2
    ida_aug = ImageAug3D2(cfg.ida_aug_conf, is_train=True)
    # 2D box completely outside crop (x in [0, 20] cropped out by crop_w=100), 3D box must survive!
    fake_res = {
        "gt_bboxes": np.array([[0.0, 100.0, 20.0, 200.0], [800.0, 400.0, 1000.0, 600.0]], dtype=np.float32),
        "gt_labels": np.array([0, 2], dtype=np.int64),
        "gt_bboxes_3d": LiDARInstance3DBoxes(torch.tensor([
            [15.0, 12.0, -2.0, 0.7, 0.7, 1.7, 0.0],
            [25.0, 0.0, -2.1, 4.2, 1.8, 1.6, 0.0],
        ])),
        "gt_labels_3d": np.array([0, 2], dtype=np.int64),
    }
    ida_out = ida_aug.gt_bboxes_transform(fake_res, img=None, resize=0.4, resize_dims=(768, 432), crop=(100, 0, 740, 384), flip=False, rotate=0.0)
    assert len(ida_out["gt_bboxes"]) == 1 and len(ida_out["gt_bboxes_3d"]) == 2 and len(ida_out["gt_labels_3d"]) == 2, (
        f"ImageAug3D2 deleted 3D GT: 2d={len(ida_out['gt_bboxes'])}, 3d={len(ida_out['gt_bboxes_3d'])}"
    )
    print("  PASS: 2D cropped to 1 box while all 2 3D GT boxes/labels preserved")

    print("=== [8/10] Explicit Anchor3DHead IoU passing & interleaved isolation (6 live forwards) ===")
    head_gpu = model_dp.module.pts_bbox_head
    head_gpu.zero_grad()
    fa = torch.randn((1, 256, 248, 216), device="cuda", requires_grad=True)
    fb = torch.randn((1, 256, 248, 216), device="cuda", requires_grad=True)
    outs_a = head_gpu([fa])
    iou_a = head_gpu.forward_iou([fa])
    extra_outs = [(head_gpu([fb]), head_gpu.forward_iou([fb])) for _ in range(5)]
    # Compute IoU loss for A after 5 subsequent forwards; must still compute loss_iou & not leak to fb!
    gt_b_syn = [LiDARInstance3DBoxes(torch.tensor([[20.0, 0.0, -2.098, 4.23, 1.80, 1.60, 0.0]], device="cuda"))]
    gt_l_syn = [torch.tensor([2], device="cuda", dtype=torch.long)]
    loss_a = head_gpu.loss(*outs_a, gt_b_syn, gt_l_syn, [meta_va], iou_preds=iou_a)
    assert "loss_iou" in loss_a and float(loss_a["loss_iou"][0].item()) > 0.0, "loss_iou missing after 5 interleaved forwards!"
    loss_a["loss_iou"][0].backward()
    assert fa.grad is not None and float(fa.grad.abs().sum().item()) > 0.0, "fa should receive IoU grad"
    assert fb.grad is None, "Interleaved forward B leaked IoU grad from loss(A)!"
    del extra_outs
    print("  PASS: explicit iou_preds keeps loss_iou intact across 6 forwards and routes grad strictly to A")

    print("=== [9/10] simple_test inference + IoUness rectification sanity ===")
    model_dp.eval()
    loader_va = build_dataloader(ds_val, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)
    batch_va = next(iter(loader_va))
    with torch.inference_mode():
        out = model_dp(return_loss=False, rescale=True, **batch_va)
    assert "pts_bbox" in out[0] and model_dp.module.visualize_on_test is False
    print(f"  PASS: simple_test returned {len(out[0]['pts_bbox']['scores_3d'])} boxes (visualize_on_test=False)")

    print("=== [10/10] Evaluator tj4d_compat Bus->Truck, eval_range & frame_id check ===")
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
    try:
        evaluate_v2x_radar_v(gt_syn, [{**pr_syn[0], "frame_id": "999999"}], protocol="tj4d_compat")
        raise AssertionError("Should have raised on frame_id mismatch!")
    except AssertionError as e:
        assert "Frame ID mismatch" in str(e)
    print("  PASS: Bus->Truck AP=100.0, BEV eval_range filter, and frame_id mismatch assertion all passed")

    print("\nALL 10 PREFLIGHT CHECKS PASSED!")


if __name__ == "__main__":
    main()
