"""CPU coverage for the COLMAP-only command without a Hub download."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image

import infer


def test_defaults_keep_all_exports():
    args = infer.parse_args([])
    assert not args.colmap_only
    assert args.save_gs and args.save_rendered and args.save_colmap
    assert args.save_depth and args.save_normal and args.save_pointmap


def test_colmap_only_skips_gaussians_and_preserves_pixel_order(tmp_path, monkeypatch):
    photos = tmp_path / "views"
    photos.mkdir()
    for i in range(3):
        Image.new("RGB", (28, 28), (i * 50, 0, 0)).save(photos / f"{i}.png")

    def predict(views, cond_flags):
        _, frames, _, height, width = views["img"].shape
        shape = (1, frames, height, width)
        depth = torch.ones(*shape, 1)
        depth[:, 1] = 0  # Empty frames must not renumber subsequent observations.
        return {
            "camera_params": torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1.0]).repeat(1, frames, 1),
            "pts3d_conf": torch.ones(shape),
            "depth": depth,
            "normals": torch.tensor([0, 0, 1.0]).expand(*shape, 3),
        }

    model = Mock(side_effect=predict)
    model.to.return_value = model
    load = Mock(return_value=model)
    monkeypatch.setattr(infer.WorldMirror, "from_pretrained", load)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    build = Mock(return_value=SimpleNamespace(images={}, write=Mock()))
    monkeypatch.setitem(
        sys.modules, "src.utils.build_pycolmap_recon",
        SimpleNamespace(build_pycolmap_reconstruction=build),
    )
    monkeypatch.setattr(sys, "argv", [
        "infer.py", "--input_path", str(photos), "--output_path", str(tmp_path / "out"),
        "--colmap_only", "--target_size", "28",
    ])
    infer.main()

    assert load.call_args.kwargs["enable_gs"] is False
    data = build.call_args.kwargs
    pixels = data["pixel_coords"]
    assert pixels.shape == (2 * 28 * 28, 3)
    np.testing.assert_array_equal(pixels[[0, 1, -1]], [[0, 0, 0], [1, 0, 0], [27, 27, 2]])
    np.testing.assert_array_equal(data["point_colors"][:, 0], pixels[:, 2] * 50)
    output = tmp_path / "out" / "views"
    assert {path.name for path in output.iterdir()} == {"images", "images_resized", "sparse"}
    build.return_value.write.assert_called_once_with(str(output / "sparse" / "0"))
    assert (output / "sparse" / "0" / "points3D.ply").is_file()
