"""Round-trip point identities and their per-frame observation order."""

import tempfile
import unittest

import numpy as np
import pycolmap

from src.utils.build_pycolmap_recon import build_pycolmap_reconstruction


class ColmapTracksTest(unittest.TestCase):
    def check_tracks(self, frame_ids, shared):
        n = len(frame_ids)
        ids = np.arange(n)
        pixels = np.column_stack((ids, ids + 1, frame_ids)).astype(np.int32)
        points = np.column_stack((ids, ids, ids + 2)).astype(np.float64)
        colors = np.repeat(ids[:, None], 3, axis=1).astype(np.uint8)
        poses = np.repeat(np.eye(4)[None], 6, axis=0)
        intrinsics = np.repeat(np.eye(3)[None], 6, axis=0)
        model = build_pycolmap_reconstruction(
            points, pixels, colors, poses, intrinsics, (32, 32),
            shared_camera_model=shared,
        )
        with tempfile.TemporaryDirectory() as directory:
            model.write(directory)
            scene = pycolmap.Reconstruction(directory)
        self.assertEqual(len(scene.images), len(poses))
        self.assertEqual(len(scene.cameras), 1 if shared else len(poses))
        self.assertEqual(len(scene.points3D), n)
        for frame in range(len(poses)):
            observed = scene.images[frame + 1].points2D
            expected = np.flatnonzero(pixels[:, 2] == frame)
            self.assertEqual(len(observed), len(expected))
            for slot, row in enumerate(expected):
                self.assertEqual(observed[slot].point3D_id, row + 1)
                np.testing.assert_array_equal(observed[slot].xy, pixels[row, :2])
                point = scene.points3D[row + 1]
                np.testing.assert_array_equal(point.xyz, points[row])
                np.testing.assert_array_equal(point.color, colors[row])
                self.assertEqual(len(point.track.elements), 1)
                link = point.track.elements[0]
                self.assertEqual((link.image_id, link.point2D_idx), (frame + 1, slot))

    def test_ordered_with_empty_frames(self):
        self.check_tracks([1, 1, 1, 3, 4, 4], shared=True)

    def test_interleaved(self):
        self.check_tracks([4, 1, 1, 3, 4, 1], shared=False)

    def test_empty(self):
        self.check_tracks([], shared=False)
