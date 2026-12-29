import time
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from vjepa_policy.datasets.lerobot_video import LeRobotVideoDataset
from vjepa_policy.datasets.transforms import VideoClipTransform


ROOT = Path.home() / "project/dataset/bobbin_all_5"
STATS_PATH = Path("configs/rby1_dataset_stats.json")

CAMERA_KEYS = [
    "observation.images.front",
    "observation.images.left",
    "observation.images.right",
]

transform = VideoClipTransform(
    size=(256, 256),
    mean=(0.5, 0.5, 0.5),
    std=(0.5, 0.5, 0.5),
    resize_mode="letterbox",
)

print("========== BUILD TRAINING DATASET ==========")

start = time.perf_counter()

dataset = LeRobotVideoDataset(
    dataset_dirs=[ROOT],
    video_keys=CAMERA_KEYS,

    num_frames=49,
    past_frames=6,
    video_stride=6,

    action_key="action",
    state_key="observation.state",

    action_indices=list(range(31)),
    state_indices=list(range(24)),
    relative_action_indices=None,

    video_transform=transform,
    view_combiner="independent",

    text_cache_dir="cache/rby1_t5",

    prompt_template=(
        "A video recorded from a robot's point of view "
        "executing the following instruction: "
        "Pick up the six bobbins from the cart one by one "
        "in a fixed sequence, and place each bobbin "
        "into its designated slot on the rack."
    ),
    context_len=129,
    instruction_field="task",

    action_normalization="QUANTILE",
    state_normalization="QUANTILE",
    clip_normalized=False,

    stats_output_path=STATS_PATH,

    video_backend="pyav",
    require_full_future_window=True,
)

print("Build time:", time.perf_counter() - start)
print("Episodes:", dataset.num_episodes)
print("Dataset length:", len(dataset))
print("Video offsets:", dataset.video_offsets)
print("Action dim:", dataset.action_dim)
print("State dim:", dataset.state_dim)

assert dataset.num_episodes == 624
assert len(dataset) == 1781175
assert dataset.action_dim == 31
assert dataset.state_dim == 24


print("\n========== NORMALIZATION ==========")

sample = dataset[100]

for key in ["video", "action", "proprio"]:
    x = sample[key]
    print(
        key,
        "shape:", tuple(x.shape),
        "min:", x.min().item(),
        "max:", x.max().item(),
    )
    assert torch.isfinite(x).all()

assert sample["action"].shape == (48, 31)
assert sample["proprio"].shape == (24,)


print("\n========== NORMALIZATION ROUND TRIP ==========")

inner = dataset.datasets[0]
normalizer = dataset.normalizer

# Retrieve the original sample without normalization.
inner.action_state_normalizer = None

try:
    raw = dataset[100]
finally:
    inner.set_normalizer(normalizer)

restored = normalizer.unnormalize({
    "action": sample["action"],
    "observation.state": sample["proprio"],
})

action_error = (
    restored["action"] - raw["action"]
).abs().max().item()

state_error = (
    restored["observation.state"] - raw["proprio"]
).abs().max().item()

print("Action reconstruction error:", action_error)
print("State reconstruction error:", state_error)

assert action_error < 1e-5
assert state_error < 1e-5

print("[PASS] Normalization round trip")


print("\n========== MULTI-EPISODE VALIDATION ==========")

indices = [
    0,
    3156,
    3157,
    len(dataset) // 4,
    len(dataset) // 2,
    len(dataset) - 1,
]

for idx in indices:
    s = dataset[idx]

    print(
        f"Index {idx}:",
        "action_pad =", s["action_is_pad"].sum().item(),
        "future_pad =", s["image_is_pad"][2:].sum().item(),
    )

    assert not s["action_is_pad"].any()
    assert not s["image_is_pad"][2:].any()

print("[PASS] Multi-episode sampling")


print("\n========== DATALOADER ==========")

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0,
)

start = time.perf_counter()
batch = next(iter(loader))

print("Batch load time:", time.perf_counter() - start)

for key, value in batch.items():
    if isinstance(value, torch.Tensor):
        print(key, tuple(value.shape), value.dtype)

assert batch["video"].shape == (2, 3, 3, 10, 256, 256)
assert batch["action"].shape == (2, 48, 31)
assert batch["proprio"].shape == (2, 24)

assert STATS_PATH.is_file()

print("\nStats saved:", STATS_PATH)
print("[PASS] RB-Y1 training dataset")


print("\n========== TEXT CONDITIONING ==========")

print("Original task:", sample["task"])
print("Training prompt:", sample["prompt"])

print("Context:", batch["context"].shape)
print("Context mask:", batch["context_mask"].shape)
print("Valid tokens:", batch["context_mask"].sum(dim=-1))

assert batch["context"].shape == (2, 129, 4096)
assert batch["context_mask"].shape == (2, 129)
assert torch.isfinite(batch["context"]).all()
assert torch.equal(batch["context"][0], batch["context"][1])

print("[PASS] RB-Y1 text conditioning")
