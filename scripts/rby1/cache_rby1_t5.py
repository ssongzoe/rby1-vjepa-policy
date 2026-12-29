from vjepa_policy.text_embeddings import encode_prompts
from vjepa_policy.datasets.prompts import DEFAULT_PROMPT

TASK = (
    "Pick up the six bobbins from the cart one by one in a fixed sequence, "
    "and place each bobbin into its designated slot on the rack."
)

prompt = DEFAULT_PROMPT.format(task=TASK)

print("Prompt:", prompt, flush=True)

encode_prompts(
    prompts=[prompt],
    cache_dir="cache/rby1_t5",
    model_name="google/t5-v1_1-xxl",
    context_length=129,
    device="cpu",
)

print("[PASS] RB-Y1 T5 embedding cache")
