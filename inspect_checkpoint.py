
import torch

checkpoint_path = "results/checkpoints/baseline_1pct.pt"

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu"
)

print("Checkpoint type:", type(checkpoint))

if isinstance(checkpoint, dict):
    print("\nCheckpoint keys:")
    for key in checkpoint.keys():
        print(key)

    if "model_state_dict" in checkpoint:
        print("\nFormat: Dictionary containing model_state_dict")
    else:
        print("\nFormat: Possibly a direct state dictionary")
