# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Glimmer 1.0/1.5 layout, pooling, weight mapping and metadata regressions."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.models.muse_glimmer import (
    MuseGlimmerForCausalLM,
    MuseGlimmerMultiModalDataParser,
    MuseGlimmerMultiModalProcessor,
    MuseGlimmerProcessingInfo,
    MuseGlimmerVisionEncoder,
    _sample_video_indices,
    _validate_video_compression_ratio,
)
from vllm.multimodal.media.connector import MediaConnector
from vllm.multimodal.parse import VideoProcessorItems
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.muse_glimmer import MuseGlimmerConfig
from vllm.utils.torch_utils import set_default_torch_dtype


@pytest.mark.parametrize("use_ij", [False, True])
def test_glimmer_pos_emb_layout_matches_grid_sample(use_ij: bool) -> None:
    # A non-square grid distinguishes 1.5 ij from legacy xy positions.
    grid_height, grid_width = 6, 10
    encoder = SimpleNamespace(
        pos_emb_height=32, pos_emb_width=32, use_ij_pos_encoding=use_ij
    )
    table = torch.randn(32, 32, 8, dtype=torch.float64)

    indices, weights = MuseGlimmerVisionEncoder._get_pos_emb_layout(
        encoder, grid_height, grid_width
    )
    actual = (
        table.reshape(32 * 32, 8)[torch.from_numpy(indices)]
        * torch.from_numpy(weights).double()[..., None]
    ).sum(0)

    pos_h = (torch.arange(grid_height, dtype=torch.float64) + 0.5) / grid_height * 2 - 1
    pos_w = (torch.arange(grid_width, dtype=torch.float64) + 0.5) / grid_width * 2 - 1
    if use_ij:
        y, x = torch.meshgrid(pos_h, pos_w, indexing="ij")
    else:
        x, y = torch.meshgrid(pos_h, pos_w, indexing="xy")
    grid = torch.stack((x, y), dim=-1)[None]
    expected = F.grid_sample(
        table.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False
    )[0].reshape(8, -1)
    torch.testing.assert_close(actual, expected.T, rtol=0, atol=5e-5)


@pytest.mark.cpu_test
def test_glimmer_quantized_vision_names() -> None:
    # ModelOpt uses module names for quantization rules and full keys for scales.
    mapper = MuseGlimmerForCausalLM.hf_to_vllm_mapper
    assert mapper.apply_list(
        [
            "model.vision_tower.layers.0.mlp.fc1",
            "model.vision_tower.layers.0.mlp.fc2.weight_scale_inv",
            "model.vision_tower.layers.0.attn.proj.weight_scale_inv",
            # FP8 block scales outside the vision tower keep their name.
            "model.language_model.layers.0.mlp.down_proj.weight_scale_inv",
        ]
    ) == [
        "vision_encoder.transformer.0.mlp.c_fc",
        "vision_encoder.transformer.0.mlp.c_proj.weight_scale",
        "vision_encoder.transformer.0.attn.o_proj.weight_scale",
        "model.layers.0.mlp.down_proj.weight_scale_inv",
    ]


@pytest.mark.parametrize("modality", ["image", "video"])
@pytest.mark.parametrize("allow_missing", [False, True])
def test_rejects_supplied_embeddings(modality: str, allow_missing: bool):
    parser = MuseGlimmerMultiModalDataParser(
        spatial_merge_size=2,
        expected_hidden_size=16,
        allow_missing_mm_embeddings=allow_missing,
    )
    grid = torch.tensor([[1, 4, 4]])
    embeds = torch.zeros(4, 16)
    data = {f"{modality}_grid_thw": grid, f"{modality}_embeds": embeds}
    if modality == "video":
        data["video_group_timestamps"] = torch.tensor([5.0])
    for item in (data, embeds.unsqueeze(0)):
        with pytest.raises(ValueError, match=f"Muse Glimmer.*{modality}_grid_thw"):
            parser.parse_mm_data({modality: item})


def test_compressed_video_grid_and_sampling() -> None:
    # Pool each time group independently before spatial merging.
    x = torch.arange(96, dtype=torch.float32).reshape(48, 2)
    ratio, pool_factor = _validate_video_compression_ratio(4)
    features, grids = MuseGlimmerVisionEncoder._pool_video_features(
        x, [(4, 8), (4, 4)], pool_factor
    )
    assert grids == [(2, 4), (2, 2)]
    expected = []
    for frame in (x[:32].view(4, 8, 2), x[32:].view(4, 4, 2)):
        pooled = F.avg_pool2d(frame.permute(2, 0, 1), pool_factor)
        expected.append(pooled.permute(1, 2, 0).reshape(-1, 2))
    torch.testing.assert_close(features, torch.cat(expected))
    assert features.shape[0] * ratio == x.shape[0]
    assert _sample_video_indices(16, 8, 2, 600, 2) == [0, 5, 10, 15]


def test_video_metadata_survives_partial_cache_hit() -> None:
    parser = MuseGlimmerMultiModalDataParser(spatial_merge_size=2)
    frames = np.zeros((2, 56, 56, 3), dtype=np.uint8)
    metadata = [
        {"fps": 24.0, "frames_indices": [0, 12]},
        {"fps": 24.0, "frames_indices": [24, 36]},
    ]
    items = parser.parse_mm_data({"video": [(frames, m) for m in metadata]})
    hashes = ProcessorInputs([], items).get_mm_hashes("glimmer", "sha256")
    assert hashes["video"][0] != hashes["video"][1]

    def parse(data, *, validate):
        return parser.parse_mm_data(data)

    processor = SimpleNamespace(info=SimpleNamespace(parse_mm_data=parse))
    cache = SimpleNamespace(is_cached=lambda _: [True, False])
    _, misses = MuseGlimmerMultiModalProcessor._get_cache_missing_items(
        processor, cache, items, hashes
    )
    assert misses.get_items("video", VideoProcessorItems).metadata == metadata[1:]


@pytest.mark.parametrize("overrides", [{}, {"num_frames": 50, "fps": 1.0}])
def test_video_loader_defaults(monkeypatch, overrides) -> None:
    video = SimpleNamespace(num_frames=600, fps=2.0)
    info = SimpleNamespace(
        supported_mm_limits={"video": None},
        get_hf_processor=lambda: SimpleNamespace(video_processor=video),
    )
    defaults = MuseGlimmerProcessingInfo.get_video_frame_limits(info)
    connector = MediaConnector(media_io_kwargs={"video": overrides})

    def capture(url, io, **kwargs):
        return io.num_frames, io.kwargs["fps"]

    async def capture_async(*args, **kwargs):
        return capture(*args, **kwargs)

    monkeypatch.setattr(connector, "load_from_url", capture)
    monkeypatch.setattr(connector, "load_from_url_async", capture_async)
    expected = (overrides.get("num_frames", 600), overrides.get("fps", 2.0))
    assert connector.fetch_video("test", video_io_defaults=defaults) == expected
    assert (
        asyncio.run(connector.fetch_video_async("test", video_io_defaults=defaults))
        == expected
    )
    assert defaults == {"num_frames": 600, "fps": 2.0}


def _tiny_glimmer_encoder(
    layer_types: list[str],
    dtype: torch.dtype,
    pos_emb_size: int = 4,
    **vision_kwargs: object,
) -> MuseGlimmerVisionEncoder:
    config = MuseGlimmerConfig(
        vision_config=dict(
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_hidden_layers=len(layer_types),
            layer_types=layer_types,
            pos_emb_height=pos_emb_size,
            pos_emb_width=pos_emb_size,
            **vision_kwargs,
        ),
        out_hidden_size=256,
    )
    with torch.device("cuda"), set_default_torch_dtype(dtype):
        encoder = MuseGlimmerVisionEncoder(config)
    with torch.no_grad():
        for param in encoder.parameters():
            param.normal_(std=0.1)
    return encoder


def _pixel_values(grid_thw: torch.Tensor, encoder: MuseGlimmerVisionEncoder):
    return torch.randn(
        int(grid_thw.prod(-1).sum()),
        encoder.conv1_linear.in_features,
        device="cuda",
        dtype=encoder.conv1_linear.weight.dtype,
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
def test_glimmer_video_pools_before_pixel_shuffle(
    default_vllm_config, dist_init
) -> None:
    encoder = _tiny_glimmer_encoder(
        ["window_attention"], torch.float32, video_compression_ratio=4
    )
    grid_thw = torch.tensor([[2, 8, 12]])
    pixels = _pixel_values(grid_thw, encoder)

    # The unpooled path packs each 2x2 block into four channels per feature.
    image = encoder(pixels, grid_thw)
    pooled = image.view(2, 4, 6, -1, 4).mean(-1)
    expected = F.pixel_unshuffle(pooled.movedim(-1, 1), 2).movedim(1, -1)
    video = encoder(pixels, grid_thw, pool_factor=encoder.video_pool_factor)
    torch.testing.assert_close(video, expected.reshape(12, -1))
