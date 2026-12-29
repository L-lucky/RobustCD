"""Matched single-image transformations for unit-range RGB tensors, before normalization."""
import hashlib
import io
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

LEVELS = {
    "gaussian_noise": (0.02, 0.05, 0.10),
    "gaussian_blur": ((0.8, 5), (1.5, 9), (2.5, 13)),
    "brightness": (0.85, 0.70, 0.55),
    "jpeg": (75, 50, 25),
    "translation": (1, 3, 5),
    "local_shift": (1, 3, 5),       # peak Euclidean displacement, px
    "haze": (0.15, 0.30, 0.45),    # peak optical opacity, not cloud coverage
}
RANDOM = {"gaussian_noise", "local_shift", "haze"}


def sc1_noise(a, b, level, seed, batch_index):
    """Match TCR tcr/evaluate.py + tcr/corruptions.py on the original device."""
    key = f"{seed}:gaussian_noise:{level}:{batch_index}".encode("utf8")
    batch_seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "little")
    generator = torch.Generator(device=a.device).manual_seed(batch_seed)
    z = torch.randn(a.shape, device=a.device, dtype=a.dtype, generator=generator)
    noise = LEVELS["gaussian_noise"][level-1] * z
    return (a + noise).clamp(0, 1), (b + noise).clamp(0, 1), torch.full((len(a), 2), float("nan"))


def field(seed, dataset, name, family, shape):
    # No date, model, severity, batch index or worker ID in the random key.
    key = f"{seed}|{dataset}|{name}|{family}".encode()
    g = torch.Generator(device="cpu")
    g.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    return torch.randn(shape, generator=g, dtype=torch.float32)


def jpeg(x, quality):
    with io.BytesIO() as stream:
        rgb = (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        Image.fromarray(rgb).save(stream, format="JPEG", quality=quality)
        stream.seek(0)
        with Image.open(stream) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.float32)
    return torch.from_numpy(rgb).permute(2, 0, 1) / 255


def matched(a, b, names, dataset, family, level, seed):
    """Return two modified images, to be evaluated separately, and per-pair field statistics.

    Inputs and field generation stay on CPU for the same protocol on CPU and CUDA.
    Statistics are [mean, maximum] of shift magnitude or haze opacity, NaN otherwise.
    """
    if a.shape != b.shape or a.ndim != 4 or a.shape[:2] != (len(names), 3):
        raise ValueError("Expected matching batches of named RGB pairs.")
    if level not in (1, 2, 3):
        raise ValueError("Expected severity 1, 2 or 3.")
    n, _, h, w = a.shape
    v = LEVELS[family][level-1]
    stats = torch.full((n, 2), float("nan"))

    def rand(shape):
        return torch.stack([field(seed, dataset, name, family, shape) for name in names])

    x = torch.cat((a, b))
    if family == "gaussian_noise":
        z = rand((3, h, w))
        y = x + v * z.repeat(2, 1, 1, 1)
    elif family == "gaussian_blur":
        sigma, k = v
        r = k // 2
        z = torch.arange(-r, r+1, dtype=x.dtype)
        g = torch.exp(-z.square() / (2*sigma**2))
        g = g / g.sum()
        kernel = torch.outer(g, g).expand(3, 1, k, k)
        y = F.conv2d(F.pad(x, (r,)*4, mode="reflect"), kernel, groups=3)
    elif family == "brightness":
        y = x * v
    elif family == "jpeg":
        y = torch.stack([jpeg(im, v) for im in x])
    elif family == "translation":
        y = F.pad(x, (v, 0, v, 0), mode="reflect")[..., :h, :w]
    elif family == "local_shift":
        flow = F.interpolate(rand((2, 5, 5)), (h, w), mode="bicubic", align_corners=True)
        flow -= flow.mean((2, 3), keepdim=True)  # remove global translation
        peak = flow.norm(dim=1, keepdim=True).amax((2, 3), keepdim=True)
        flow = flow * (v / peak.clamp_min(1e-8))
        mag = flow.norm(dim=1)
        stats = torch.stack([mag.mean((1, 2)), mag.amax((1, 2))], dim=1)
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        grid = torch.stack([2*(xx-flow[:, 0])/(w-1)-1, 2*(yy-flow[:, 1])/(h-1)-1], -1)
        y = F.grid_sample(x, grid.repeat(2, 1, 1, 1), mode="bilinear",
                          padding_mode="reflection", align_corners=True)
    elif family == "haze":
        # Smooth patchy white airlight. A simple RGB proxy, not a radiative transfer model.
        z = F.interpolate(rand((1, 5, 5)), (h, w), mode="bicubic", align_corners=True)
        z = z - z.amin((2, 3), keepdim=True)
        opacity = v * z / z.amax((2, 3), keepdim=True).clamp_min(1e-8)
        stats = torch.stack([opacity.mean((1, 2, 3)), opacity.amax((1, 2, 3))], dim=1)
        y = x + (1-x) * opacity.repeat(2, 1, 1, 1)
    else:
        raise KeyError(family)
    first, second = y.clamp(0, 1).chunk(2)
    return first, second, stats
