from io import BytesIO
from pathlib import Path
from types import MethodType
from PIL import Image
import torch
from torchvision.transforms.v2 import functional as TV
from torchvision.transforms import InterpolationMode

TRAIN_MIN_PIXELS = 3136
TRAIN_MAX_PIXELS = 401408
TRAIN_VISUAL_TOKENS = 512


def open_image(image):
    if isinstance(image, dict):
        image = image.get("bytes") or image.get("path") or image.get("image")
    if isinstance(image, (str, Path, bytes)):
        with Image.open(BytesIO(image) if isinstance(image, bytes) else image) as source:
            return source.convert("RGB").copy()
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return image


def _preprocess(
    self,
    images=None,
    videos=None,
    return_tensors=None,
    min_pixels=None,
    max_pixels=None,
    size=None,
    **kwargs,
):
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    assert videos is None, "This comparison protocol contains still images only."
    images = images if isinstance(images, (list, tuple)) else [images]
    min_pixels = min_pixels if min_pixels is not None else self._hintfork_min_pixels
    max_pixels = max_pixels if max_pixels is not None else self._hintfork_max_pixels
    if size is not None:
        min_pixels = size.get("shortest_edge", min_pixels)
        max_pixels = size.get("longest_edge", max_pixels)
    patch = self.patch_size
    merge = self.merge_size
    temporal = self.temporal_patch_size
    grids, values = ([], [])
    for image in images:
        image = open_image(image)
        if isinstance(image, Image.Image):
            tensor = TV.pil_to_tensor(image)
        elif isinstance(image, torch.Tensor):
            tensor = image
        else:
            tensor = torch.as_tensor(image).permute(2, 0, 1)
        assert tensor.ndim == 3 and tensor.shape[0] == 3
        height, width = smart_resize(
            *tensor.shape[-2:], factor=patch * merge, min_pixels=min_pixels, max_pixels=max_pixels
        )
        resized = TV.resize(
            tensor, [height, width], interpolation=InterpolationMode.BICUBIC, antialias=True
        )
        mean = torch.tensor(self.image_mean, device=resized.device) * (1.0 / self.rescale_factor)
        std = torch.tensor(self.image_std, device=resized.device) * (1.0 / self.rescale_factor)
        normalized = TV.normalize(resized.float(), mean, std)
        grid_h, grid_w = (height // patch, width // patch)
        patches = normalized.unsqueeze(0).repeat(temporal, 1, 1, 1)
        patches = patches.view(
            1, temporal, 3, grid_h // merge, merge, patch, grid_w // merge, merge, patch
        )
        values.append(
            patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(
                grid_h * grid_w, 3 * temporal * patch * patch
            )
        )
        grids.append([1, grid_h, grid_w])
    return BatchFeature(
        data={
            "pixel_values": torch.cat(values),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        },
        tensor_type=return_tensors,
    )


def configure_image_processor(image, *, training_defaults=False):
    assert image.patch_size == 14 and image.merge_size == image.temporal_patch_size == 2
    size = getattr(image, "size", {})
    image._hintfork_min_pixels = (
        TRAIN_MIN_PIXELS if training_defaults else size.get("shortest_edge", TRAIN_MIN_PIXELS)
    )
    image._hintfork_max_pixels = (
        TRAIN_MAX_PIXELS if training_defaults else size.get("longest_edge", 12845056)
    )
    if training_defaults:
        image.min_pixels, image.max_pixels = (TRAIN_MIN_PIXELS, TRAIN_MAX_PIXELS)
        image.size = {"shortest_edge": TRAIN_MIN_PIXELS, "longest_edge": TRAIN_MAX_PIXELS}
    image.preprocess = MethodType(_preprocess, image)
    return image


def configure_processor(processor, *, training_defaults=False):
    configure_image_processor(processor.image_processor, training_defaults=training_defaults)
    return processor
