"""用小型点云验证论文中的点管、时空卷积和两套任务模型。"""

import unittest

import torch
from torch.nn import functional as F

from pstnet import (
    PSTConv,
    PSTConvTranspose,
    PSTNetSegmenter,
    SpatialConv,
    classification,
    classification_loss,
    segmentation,
    segmentation_loss,
)
from pstnet.ops import (
    TubeSlice,
    group_tube_slice,
    interpolate_features,
    temporal_windows,
)
from pstnet.pst_conv_transpose import distribute_to_frames


class PointTubeTests(unittest.TestCase):
    def test_temporal_windows(self):
        windows = temporal_windows(5, kernel_size=3, stride=2, padding=(1, 1))
        self.assertEqual(windows, ((None, 0, 1), (1, 2, 3), (3, 4, None)))
        self.assertEqual(temporal_windows(5, kernel_size=3, stride=2, padding=(1, 0)), windows[:2])
        with self.assertRaises(ValueError):
            temporal_windows(5, kernel_size=2, stride=1, padding=(0, 0))
        with self.assertRaises(ValueError):
            temporal_windows(2, kernel_size=3, stride=1, padding=(0, 0))

    def test_sparse_and_empty_balls(self):
        xyz = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]]])
        anchors = torch.tensor([[[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]]])
        tube = group_tube_slice(xyz, anchors, xyz[..., :1] + 1, radius=1.0, nsamples=7)
        self.assertEqual(tube.valid.tolist(), [[True, False]])
        self.assertEqual(set(tube.offsets[0, 0, :, 0].tolist()), {0.0, 1.0})
        torch.testing.assert_close(tube.features[0, 0], tube.offsets[0, 0, :, :1] + 1)
        self.assertEqual(tube.offsets[0, 1].count_nonzero(), 0)
        self.assertEqual(tube.features[0, 1].count_nonzero(), 0)

    def test_spatial_kernel_product(self):
        layer = SpatialConv(1, (1,))
        with torch.no_grad():
            layer.displacement.weight.copy_(torch.tensor([[1.0, 2.0, 0.0]]))
            layer.feature.weight.fill_(3)
        offsets = torch.tensor([[[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]]])
        features = torch.tensor([[[[2.0], [1.0]]]])
        out = layer(TubeSlice(offsets, features, torch.tensor([[True]])))
        # 两个邻居分别贡献 1×6 和 4×3。
        torch.testing.assert_close(out, torch.tensor([[[18.0]]]))

    def test_fixed_anchors_and_temporal_order(self):
        layer = PSTConv(
            0,
            (1,),
            1,
            radius=10,
            nsamples=1,
            spatial_stride=1,
            temporal_kernel_size=3,
            temporal_stride=2,
            temporal_padding=(1, 1),
        )
        with torch.no_grad():
            layer.spatial.displacement.weight.copy_(torch.tensor([[1.0, 0.0, 0.0]]))
            layer.temporal.conv.weight.copy_(torch.tensor([[[1.0, 2.0, 4.0]]]))
        xyz = torch.zeros(1, 5, 1, 3)
        xyz[0, :, 0, 0] = torch.tensor([0.0, 1.0, 3.0, 6.0, 10.0])
        anchors, out = layer(xyz)
        torch.testing.assert_close(anchors, xyz[:, ::2])
        # 中间窗口的位移是 (-2, 0, 3)，沿时间加权得到 -2 + 4×3 = 10。
        torch.testing.assert_close(out, torch.tensor([4.0, 10.0, -4.0]).view(1, 3, 1, 1))

    def test_overlapping_windows_keep_separate_points(self):
        xyz = torch.arange(9.0).reshape(1, 3, 1, 3)
        expanded = torch.arange(9.0).reshape(1, 3, 1, 3, 1)
        frames = distribute_to_frames(xyz, expanded, target_frames=5, temporal_stride=2, temporal_padding=(1, 1))
        self.assertEqual([p.shape[1] for p, _ in frames], [1, 2, 1, 2, 1])
        torch.testing.assert_close(frames[1][0], xyz[:, :2, 0])
        self.assertEqual([v.flatten().tolist() for _, v in frames], [[1], [2, 3], [4], [5, 6], [7]])

    def test_interpolation_coincidence_distance_and_empty_ball(self):
        src = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]])
        dst = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [9.0, 0.0, 0.0]]], requires_grad=True)
        features = torch.tensor([[[1.0], [3.0], [10.0]]], requires_grad=True)
        out = interpolate_features(dst, src, features, radius=3.0)
        torch.testing.assert_close(out.flatten(), torch.tensor([2.0, 26 / 9, 0.0]))
        out.sum().backward()
        self.assertTrue(torch.isfinite(dst.grad).all())
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_transpose_preserves_target_order_and_skip(self):
        layer = PSTConvTranspose(1, 1, 1, radius=0.5, temporal_kernel_size=3, skip_channels=1)
        with torch.no_grad():
            layer.temporal.weight.copy_(torch.tensor([[1.0], [2.0], [3.0]]))
            layer.spatial.weight.copy_(torch.tensor([[1.0, 10.0]]))
        xyz = torch.tensor([[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]])
        features = torch.tensor([[[[2.0], [5.0]]]])
        # 恢复三帧，第一帧和第三帧的目标点序与粗层相反。
        target = torch.cat((xyz.flip(2), xyz, xyz.flip(2)), dim=1)
        skip = torch.arange(6.0).reshape(1, 3, 2, 1)
        points, output = layer(xyz, features, target, skip)
        torch.testing.assert_close(points, target)
        expected = torch.tensor([5.0, 2.0, 4.0, 10.0, 15.0, 6.0]).reshape_as(skip)
        torch.testing.assert_close(output, expected + 10 * skip)


class ModelTests(unittest.TestCase):
    def test_classification_backward(self):
        model = classification.get_model(5)
        logits = model(torch.rand(1, 9, 33, 3))
        self.assertEqual(logits.shape, (1, 5))
        loss = classification_loss(logits, torch.tensor([2]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_segmentation_backward(self):
        model = segmentation.get_model(4)
        xyz = torch.rand(1, 3, 129, 3)
        rgb = torch.rand_like(xyz, requires_grad=True)
        logits = model(xyz, rgb)
        self.assertEqual(logits.shape, (1, 3, 129, 4))
        targets = torch.randint(4, (1, 3, 129))
        loss = segmentation_loss(logits, targets)
        torch.testing.assert_close(loss, F.cross_entropy(logits.reshape(-1, 4), targets.flatten()))
        loss.backward()
        self.assertTrue(torch.isfinite(rgb.grad).all())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_xyz_only_segmentation(self):
        model = PSTNetSegmenter(4, in_channels=0).eval()
        with torch.inference_mode():
            self.assertEqual(model(torch.rand(1, 3, 128, 3)).shape, (1, 3, 128, 4))
        with self.assertRaises(ValueError):
            model(torch.rand(1, 2, 128, 3))
