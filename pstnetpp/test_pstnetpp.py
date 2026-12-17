"""验证 PSTNet++ 的点管、时间分支、特征传播和三种任务。无需数据集。"""

import unittest

import torch
from torch.nn import functional as F

from pstnetpp import (
    PSTNetPPSceneFlow,
    PSTNetPPSegmenter,
    PSTOp,
    PSTTransOp,
    SpatialOp,
    TemporalOp,
    classification,
    classification_loss,
    segmentation,
    segmentation_loss,
)
from pstnetpp.ops import TubeSlice, group_tube_slice, interpolate_features, temporal_windows
from pstnetpp.pst_trans_op import distribute_to_frames


class PointTubeTests(unittest.TestCase):
    def test_windows_and_figure_2(self):
        windows = temporal_windows(5, temporal_radius=1, stride=2, padding=(1, 1))
        self.assertEqual(windows, ((None, 0, 1), (1, 2, 3), (3, 4, None)))
        self.assertEqual(temporal_windows(4, temporal_radius=1, stride=2, padding=(1, 0)), windows[:2])
        layer = PSTOp(
            0,
            (8,),
            16,
            radius=1.0,
            nsamples=9,
            spatial_stride=4,
            temporal_radius=1,
            temporal_stride=2,
            temporal_padding=(1, 1),
        )
        # 每个点的 x 值标记所在帧，可以直接核对 FPS 的来源。
        xyz = torch.rand(2, 5, 8, 3)
        xyz[..., 0] = torch.arange(5.0).view(1, 5, 1)
        anchors, features = layer(xyz)
        self.assertEqual(anchors.shape, (2, 3, 2, 3))
        self.assertEqual(features.shape, (2, 3, 2, 16))
        torch.testing.assert_close(anchors[..., 0], xyz[:, ::2, :2, 0])

    def test_reject_invalid_windows(self):
        # 窗口超长、末尾不整除、锚帧落入填充、非正步长。
        for length, stride, padding in [(2, 1, (0, 0)), (5, 2, (1, 0)), (3, 1, (2, 0)), (3, 0, (0, 0))]:
            with self.subTest(length=length, stride=stride, padding=padding), self.assertRaises(ValueError):
                temporal_windows(length, temporal_radius=1, stride=stride, padding=padding)

    def test_sparse_ball_and_empty_ball(self):
        xyz = torch.tensor([[[0.0, 0, 0], [1.0, 0, 0], [3.0, 0, 0]]])
        centers = torch.tensor([[[0.0, 0, 0], [5.0, 0, 0]]])
        tube = group_tube_slice(xyz, centers, xyz[..., :1] + 1, radius=1.0, nsamples=7)
        self.assertEqual(tube.valid.tolist(), [[True, False]])
        self.assertEqual(set(tube.offsets[0, 0, :, 0].tolist()), {0.0, 1.0})
        torch.testing.assert_close(tube.features[0, 0], tube.offsets[0, 0, :, :1] + 1)
        self.assertEqual(tube.features[0, 1].count_nonzero(), 0)
        self.assertEqual(tube.offsets[0, 1].count_nonzero(), 0)

    def test_spatial_mlp_then_channelwise_max(self):
        layer = SpatialOp(1, (2,))
        with torch.no_grad():
            # 输入通道依次是 F、Δx、Δy、Δz。两个通道的最大值来自不同邻居。
            layer.mlp[0].weight.copy_(torch.tensor([[2.0, 1, 0, 0], [0.0, 0, -1, 0]]))
        offsets = torch.tensor([[[[1.0, 2, 0], [0.0, 1, 0]]]])
        features = torch.tensor([[[[3.0], [2.0]]]])
        actual = layer(TubeSlice(offsets, features, torch.tensor([[True]])))
        torch.testing.assert_close(actual, torch.tensor([[[7.0, -1.0]]]))

    def test_empty_balls_excluded_from_normalization(self):
        layer = SpatialOp(0, (3, 2))
        points = torch.tensor([[[[1.0, 0, 0], [3.0, 0, 0]]]])
        expected = layer(TubeSlice(points, None, torch.tensor([[True]])))
        mixed = torch.cat((points, torch.zeros_like(points)), dim=1)
        actual = layer(TubeSlice(mixed, None, torch.tensor([[True, False]])))
        torch.testing.assert_close(actual[:, :1], expected)
        self.assertEqual(actual[:, 1:].count_nonzero(), 0)
        empty = layer(TubeSlice(mixed, None, torch.tensor([[False, False]])))
        self.assertEqual(empty.count_nonzero(), 0)
        empty.sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.count_nonzero() == 0 for p in layer.parameters()))

    def test_temporal_mask_and_independent_branches(self):
        layer = TemporalOp(1, 1, temporal_radius=1)
        with torch.no_grad():
            for mlp, weight in zip(layer.mlps, (1, 2, 4), strict=True):
                mlp.weight.fill_(weight)
        spatial = torch.tensor([[[[2.0], [5.0], [3.0]]]], requires_grad=True)
        actual = layer(spatial, torch.tensor([[[True, False, True]]]))
        torch.testing.assert_close(actual, torch.tensor([[[14.0]]]))
        actual.sum().backward()
        torch.testing.assert_close(spatial.grad.flatten(), torch.tensor([1.0, 0.0, 4.0]))

    def test_middle_and_last_frame_coordinates(self):
        xyz = torch.zeros(1, 3, 1, 3)
        xyz[0, :, 0, 0] = torch.tensor([0.0, 1.0, 3.0])
        # 中间锚点的位移为 (-1, 0, 2)，末帧锚点的位移为 (-3, -2, 0)。
        for last, index, expected in [(False, 1, 7.0), (True, 2, -7.0)]:
            layer = PSTOp(
                0, (1,), 1, radius=4, nsamples=1, spatial_stride=1, temporal_radius=1, anchor_last=last
            )
            with torch.no_grad():
                layer.spatial.mlp[0].weight.copy_(torch.tensor([[1.0, 0, 0]]))
                for mlp, weight in zip(layer.temporal.mlps, (1, 2, 4), strict=True):
                    mlp.weight.fill_(weight)
            anchors, result = layer(xyz)
            torch.testing.assert_close(anchors[:, 0], xyz[:, index])
            self.assertEqual(result.item(), expected)


class TransposedOpTests(unittest.TestCase):
    def test_overlapping_windows(self):
        xyz = torch.arange(9.0).reshape(1, 3, 1, 3)
        expanded = torch.arange(9.0).reshape(1, 3, 1, 3, 1)
        frames = distribute_to_frames(
            xyz, expanded, target_frames=5, temporal_stride=2, temporal_padding=(1, 1)
        )
        self.assertEqual([v.flatten().tolist() for _, v in frames], [[1], [2, 3], [4], [5, 6], [7]])
        torch.testing.assert_close(frames[1][0], xyz[:, :2, 0])
        torch.testing.assert_close(frames[3][0], xyz[:, 1:, 0])

    def test_inverse_square_interpolation(self):
        xyz = torch.tensor([[[0.0, 0, 0], [0.0, 0, 0], [3.0, 0, 0]]])
        features = torch.tensor([[[1.0], [3.0], [10.0]]], requires_grad=True)
        targets = torch.tensor([[[0.0, 0, 0], [1.0, 0, 0], [9.0, 0, 0]]], requires_grad=True)
        output = interpolate_features(targets, xyz, features, radius=3.0)
        # 重合点取均值，第二个目标的相对权重为 4:4:1，第三个目标没有邻居。
        torch.testing.assert_close(output.flatten(), torch.tensor([2.0, 26 / 9, 0.0]))
        output.sum().backward()
        self.assertTrue(torch.isfinite(targets.grad).all())
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_temporal_expansion_target_order_and_skip(self):
        layer = PSTTransOp(1, 1, 1, radius=0.5, temporal_radius=1, skip_channels=1)
        with torch.no_grad():
            for i, mlp in enumerate(layer.temporal_mlps, 1):
                mlp.weight.fill_(i)
            layer.spatial_mlp.weight.copy_(torch.tensor([[1.0, 10.0]]))
        xyz = torch.tensor([[[[0.0, 0, 0], [1.0, 0, 0]]]])
        features = torch.tensor([[[[2.0], [5.0]]]])
        target = torch.cat((xyz.flip(2), xyz, xyz.flip(2)), dim=1)
        skip = torch.arange(6.0).reshape(1, 3, 2, 1)
        points, actual = layer(xyz, features, target, skip)
        torch.testing.assert_close(points, target)
        expected = torch.tensor([5.0, 2.0, 4.0, 10.0, 15.0, 6.0]).reshape_as(skip)
        torch.testing.assert_close(actual, expected + 10 * skip)


class ModelTests(unittest.TestCase):
    def check_backward(self, model, loss):
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_classification(self):
        model = classification.get_model(5)
        xyz = torch.rand(2, 8, 33, 3)
        logits = model(xyz)
        self.assertEqual(logits.shape, (2, 5))
        labels = torch.tensor([2, 4])
        loss = classification_loss(logits, labels)
        torch.testing.assert_close(loss, F.cross_entropy(logits, labels))
        self.check_backward(model, loss)
        with self.assertRaises(ValueError):
            model(xyz[:, :6])

    def test_segmentation(self):
        model = segmentation.get_model(4)
        xyz = torch.rand(1, 3, 129, 3)
        rgb = torch.rand_like(xyz, requires_grad=True)
        logits = model(xyz, rgb)
        self.assertEqual(logits.shape, (1, 3, 129, 4))
        labels = torch.randint(4, (1, 3, 129))
        loss = segmentation_loss(logits, labels)
        torch.testing.assert_close(loss, F.cross_entropy(logits.movedim(-1, 1), labels))
        self.check_backward(model, loss)
        self.assertTrue(torch.isfinite(rgb.grad).all())
        with self.assertRaises(ValueError):
            model(xyz)

    def test_segmentation_xyz_only(self):
        model = PSTNetPPSegmenter(4, in_channels=0).eval()
        with torch.inference_mode():
            self.assertEqual(model(torch.rand(1, 3, 128, 3)).shape, (1, 3, 128, 4))
        with self.assertRaises(ValueError):
            model(torch.rand(1, 2, 128, 3))

    def test_scene_flow(self):
        model = PSTNetPPSceneFlow()
        xyz = torch.rand(1, 3, 128, 3, requires_grad=True)
        flow = model(xyz)
        self.assertEqual(flow.shape, (1, 128, 3))
        self.check_backward(model, flow.square().mean())
        self.assertTrue(torch.isfinite(xyz.grad).all())
        self.assertTrue((xyz.grad.abs().sum(dim=(0, 2, 3)) > 0).all())
        # 将三帧坐标分开，用空间位置确认第三级确实在末帧采样。
        with torch.inference_mode():
            separated = xyz + torch.tensor([0.0, 10.0, 20.0]).view(1, 3, 1, 1)
            anchors, _ = model.eval().encoder(separated).level3
            self.assertTrue((anchors >= 20).all())

    def test_invalid_labels(self):
        logits = torch.rand(2, 5)
        for targets in [torch.tensor([1, -1]), torch.tensor([1, 5]), torch.ones(2), torch.ones(2, 1)]:
            with self.assertRaises(ValueError):
                classification_loss(logits, targets)
