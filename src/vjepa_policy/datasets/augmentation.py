import math

import torch
from torchvision.transforms import ColorJitter, InterpolationMode
from torchvision.transforms import functional as TF

from vjepa_policy.datasets.transforms import VideoClipTransform


class AugmentedVideoClipTransform(VideoClipTransform):

    def __init__(
        self,
        size=(256, 256),
        resize_mode="letterbox",
        mode="rby1",
        record_params=False,
    ):
        super().__init__(size=size, resize_mode=resize_mode)

        if mode not in ("prts", "rby1"):
            raise ValueError(f"Unknown augmentation: {mode}")

        self.mode = mode
        self.rotation = 3.0 if mode == "prts" else 5.0
        self.record_params = record_params
        self.last_params = {}

    def __call__(self, clip):
        if clip.ndim != 4:
            raise ValueError(f"Expected [T,C,H,W], got {clip.shape}")

        clip = clip.float()

        if clip.max() > 1.0:
            clip = clip / 255.0

        params = {
            "mode": self.mode,
            "operations": [],
            "diagnostics": {},
        }

        def record(name, value):
            if not self.record_params:
                return

            params["diagnostics"][name] = {
                "min": float(value.min()),
                "max": float(value.max()),
                "mean": float(value.mean()),
                "finite": bool(torch.isfinite(value).all()),
                "frame_means": value.mean(
                    dim=(1, 2, 3)
                ).tolist(),
            }

        record("input", clip)

        # 1. Random crop
        h, w = clip.shape[-2:]

        area_scale = torch.empty(()).uniform_(0.95, 1.0).item()
        linear_scale = math.sqrt(area_scale)

        crop_h = max(1, round(h * linear_scale))
        crop_w = max(1, round(w * linear_scale))

        top = torch.randint(0, h - crop_h + 1, ()).item()
        left = torch.randint(0, w - crop_w + 1, ()).item()

        clip = TF.crop(clip, top, left, crop_h, crop_w)

        params.update({
            "crop_area": crop_h * crop_w / (h * w),
            "crop_top": top,
            "crop_left": left,
            "crop_height": crop_h,
            "crop_width": crop_w,
        })

        params["operations"].append("crop")
        record("crop", clip)

        # 2. Color jitter
        if self.mode == "rby1":

            order, b, c, s, hue = ColorJitter.get_params(
                brightness=(0.7, 1.3),
                contrast=(0.6, 1.4),
                saturation=(0.5, 1.5),
                hue=(-0.1, 0.1),
            )

            params.update({
                "brightness": b,
                "contrast": c,
                "saturation": s,
                "hue": hue,
            })

            for op in order.tolist():

                if op == 0:
                    name = "brightness"
                    clip = TF.adjust_brightness(clip, b)

                elif op == 1:
                    name = "contrast"
                    clip = TF.adjust_contrast(clip, c)

                elif op == 2:
                    name = "saturation"
                    clip = TF.adjust_saturation(clip, s)

                elif op == 3:
                    name = "hue"
                    clip = TF.adjust_hue(clip, hue)

                params["operations"].append(name)
                record(name, clip)

        # 3. Rotation
        angle = torch.empty(()).uniform_(
            -self.rotation, self.rotation
        ).item()

        params["rotation"] = angle

        interpolation = (
            InterpolationMode.NEAREST
            if self.mode == "prts"
            else InterpolationMode.BILINEAR
        )

        clip = TF.rotate(
            clip,
            angle,
            interpolation=interpolation,
            expand=False,
            fill=0,
        )

        params["operations"].append("rotation")
        record("rotation", clip)

        # 4. Resize and normalization
        # Prevent floating-point interpolation overshoot
        # from triggering a second division by 255.
        clip = clip.clamp(0.0, 1.0)

        output = super().__call__(clip)

        params["operations"].append("resize_normalize")

        # Record output in RGB [0,1] range.
        record("output_rgb", (output + 1) / 2)

        if self.record_params:
            self.last_params = params

        return output
