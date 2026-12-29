from pathlib import Path

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vjepa_policy.datasets.lerobot_video import LeRobotVideoDataset
from vjepa_policy.datasets.transforms import VideoClipTransform
from vjepa_policy.datasets.augmentation import AugmentedVideoClipTransform

ROOT = Path.home() / "project/dataset/bobbin_all_5"
OUTPUT = Path.home() / "project/vjepa/outputs/augmentation_preview"

OUTPUT.mkdir(parents=True, exist_ok=True)

torch.manual_seed(7)

CAMERAS = [
    "observation.images.front",
    "observation.images.left",
    "observation.images.right",
]

baseline = VideoClipTransform(
    size=(256, 256),
    resize_mode="letterbox",
)

prts = AugmentedVideoClipTransform(
    size=(256, 256),
    mode="prts",
    record_params=True,
)

rby1 = AugmentedVideoClipTransform(
    size=(256, 256),
    mode="rby1",
    record_params=True,
)

# Capture the original clips before resizing or normalization.
raw_clips = []

def capture_transform(clip):
    raw_clips.append(clip.clone())
    return baseline(clip)

dataset = LeRobotVideoDataset(
    dataset_dirs=[ROOT],
    video_keys=CAMERAS,
    num_frames=49,
    past_frames=6,
    video_stride=6,
    action_indices=list(range(31)),
    state_indices=list(range(24)),
    relative_action_indices=None,
    video_transform=capture_transform,
    view_combiner="independent",
    text_cache_dir=None,
    action_normalization="QUANTILE",
    state_normalization="QUANTILE",
    clip_normalized=False,
    video_backend="pyav",
    require_full_future_window=True,
)

def to_image(clip, frame_idx=1):
    return (
        ((clip[frame_idx] + 1) / 2)
        .clamp(0, 1)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )


import copy
import json


def make_title(name, label, p):

    if not p:
        return f"{name} / Original\nLetterbox only"

    title = (
        f"{name} / {label}\n"
        f"Crop: {p['crop_area']*100:.1f}%  "
        f"Rot: {p['rotation']:+.2f} deg"
    )

    if p["mode"] == "rby1":
        title += (
            f"\nB: x{p['brightness']:.2f}  "
            f"C: x{p['contrast']:.2f}"
            f"\nS: x{p['saturation']:.2f}  "
            f"H: {p['hue']:+.3f}"
        )

        abbreviations = {
            "brightness": "B",
            "contrast": "C",
            "saturation": "S",
            "hue": "H",
        }

        order = [
            abbreviations[op]
            for op in p["operations"]
            if op in abbreviations
        ]

        title += "\nOrder: " + " > ".join(order)

    stats = p["diagnostics"]["output_rgb"]
    frame_mean = stats["frame_means"][1]

    title += f"\nRGB mean: {frame_mean:.4f}"

    if frame_mean < 0.001:
        title += "\n[BLACK FRAME]"

    if not stats["finite"]:
        title += "\n[NONFINITE]"

    return title


for idx in [500, 1500, 2500]:

    raw_clips.clear()
    sample = dataset[idx]

    assert len(raw_clips) == 3

    fig, axes = plt.subplots(
        3, 7,
        figsize=(24, 14),
        constrained_layout=True,
    )

    records = []

    for row, (name, clip) in enumerate(
        zip(["Front", "Left", "Right"], raw_clips)
    ):

        variants = [
            ("Original", baseline(clip), {})
        ]

        for mode_name, transform in [
            ("PRTS", prts),
            ("RB-Y1", rby1),
        ]:
            for n in range(1, 4):

                output = transform(clip)

                variants.append((
                    f"{mode_name} {n}",
                    output,
                    copy.deepcopy(transform.last_params),
                ))

        for col, (label, output, params) in enumerate(variants):

            ax = axes[row, col]
            ax.imshow(to_image(output))

            title = make_title(name, label, params)

            ax.set_title(
                title,
                fontsize=10,
                color="red" if "[BLACK FRAME]" in title else "black",
            )

            ax.axis("off")

            records.append({
                "sample_index": idx,
                "camera": name,
                "variant": label,
                "parameters": params,
            })

    fig.suptitle(
        f"RB-Y1 Augmentation Diagnostics | Sample {idx}",
        fontsize=18,
    )

    image_path = OUTPUT / f"sample_{idx:06d}_diagnostics.png"
    json_path = OUTPUT / f"sample_{idx:06d}_diagnostics.json"

    fig.savefig(image_path, dpi=150)
    plt.close(fig)

    json_path.write_text(
        json.dumps(records, indent=2)
    )

    print("Saved:", image_path)
    print("Saved:", json_path)

print("[PASS] Augmentation diagnostics")
