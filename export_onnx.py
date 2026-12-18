"""Export the local RMBG checkpoint to a fixed-resolution ONNX mask model."""
from pathlib import Path

import onnx
import torch
from torch import nn

from model import RMBG


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "rmbg14_model_weights.pth"
OUTPUT = ROOT / "rmbg14_model_weights.onnx"
INPUT_SIZE = 1024


class ForegroundMask(nn.Module):
    """Expose the finest-resolution saliency mask as the sole ONNX output."""

    def __init__(self, network: RMBG):
        super().__init__()
        self.network = network

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        masks = self.network(image)
        return masks[0]


def main() -> None:
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {WEIGHTS}")

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    network = RMBG()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    network.load_state_dict(state, strict=True)
    network.eval()
    export_model = ForegroundMask(network).eval()
    sample = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)

    with torch.inference_mode():
        torch.onnx.export(
            export_model,
            sample,
            str(OUTPUT),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["image"],
            output_names=["mask"],
            dynamic_axes={"image": {0: "batch"}, "mask": {0: "batch"}},
            dynamo=False,
        )

    onnx.checker.check_model(str(OUTPUT), full_check=True)
    print(f"Exported and checked: {OUTPUT}")
    print(f"Input: float32 [batch, 3, {INPUT_SIZE}, {INPUT_SIZE}]")
    print(f"Output: float32 [batch, 1, {INPUT_SIZE}, {INPUT_SIZE}]")
    print(f"File size: {OUTPUT.stat().st_size / (1024 * 1024):.1f} MiB")


if __name__ == "__main__":
    main()
