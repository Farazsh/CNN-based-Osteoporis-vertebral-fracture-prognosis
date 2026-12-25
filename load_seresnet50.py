"""Load the pretrained 3D MONAI SEResNet50 encoder from a BYOL checkpoint."""

import argparse
import os
from pathlib import Path

import torch
from monai.networks.nets import SEResNet50
from torch import nn


CHECKPOINT_NAME = "0_rtn_ckpt_epoch=99_step=98.00_v2.ckpt"
REPO_ROOT = Path(__file__).resolve().parent


def default_checkpoint() -> Path:
    if os.environ.get("MROS_BYOL_CHECKPOINT"):
        return Path(os.environ["MROS_BYOL_CHECKPOINT"]).expanduser().resolve()
    local_path = REPO_ROOT / "ca_ckpts" / CHECKPOINT_NAME
    sibling_path = REPO_ROOT.parent / "pytorch-vertebrae-networks" / "ca_ckpts" / CHECKPOINT_NAME
    return sibling_path if not local_path.is_file() and sibling_path.is_file() else local_path


def load_seresnet50(
    checkpoint_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> SEResNet50:
    """Return an eval-mode encoder that maps (N, 1, D, H, W) to (N, 2048)."""
    path = Path(checkpoint_path).expanduser() if checkpoint_path is not None else default_checkpoint()
    if not path.is_file():
        raise FileNotFoundError(f"SEResNet50 checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    prefix = "backbone."
    backbone_weights = {
        key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)
    }
    if not backbone_weights:
        raise ValueError(f"No online BYOL encoder weights with prefix {prefix!r} in {path}")

    model = SEResNet50(
        spatial_dims=3,
        in_channels=1,
        input_3x3=False,
        dropout_prob=None,
        pretrained=False,
    )
    model.last_linear = nn.Identity()
    model.load_state_dict(backbone_weights, strict=True)
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda:0")
    parser.add_argument("--smoke-test", action="store_true", help="Run a synthetic 47³ patch through the encoder")
    args = parser.parse_args()

    model = load_seresnet50(args.checkpoint, args.device)
    print(f"Loaded MONAI SEResNet50 encoder from {args.checkpoint} onto {args.device}.")
    if args.smoke_test:
        with torch.inference_mode():
            features = model(torch.zeros((1, 1, 47, 47, 47), device=args.device))
        print(f"Feature shape: {tuple(features.shape)}")


if __name__ == "__main__":
    main()
