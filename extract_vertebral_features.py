"""Cache global-average-pooled BYOL SEResNet50 stages in MrOS CSV order."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import torch
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader, Dataset

from load_seresnet50 import REPO_ROOT, default_checkpoint, load_seresnet50

DATA = Path(os.environ.get("MROS_DATA_DIR", REPO_ROOT.parent / "pytorch-vertebrae-networks" / "MrOs_dataset")).expanduser().resolve()
LABELS = Path(os.environ.get("MROS_LABELS", DATA / "MrOS_labels_v8" / "MrOs_Label_2024_clinical_censored_FAANYSPN_SQ1_10years_splitv8_testsplit0.csv")).expanduser().resolve()
WIDTHS = {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048}


class Patches(Dataset):
    def __init__(self, directory, names):
        self.directory = directory
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        path = self.directory / self.names[index]
        volume = nib.load(path).get_fdata(dtype=np.float32)
        if volume.ndim != 3 or not np.isfinite(volume).all() or volume.min() == volume.max():
            raise ValueError(f"Invalid CT patch: {path}")
        image = torch.from_numpy(volume).clamp(-100, 1000).add(100).div(1100)
        return interpolate(image[None, None], size=(47, 47, 47),
                           mode="trilinear", align_corners=False)[0]


def manifest(labels, directory):
    with labels.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))
    names = [row["Filename"] for row in rows]
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected a nonempty manifest with unique filenames")
    for row in rows:
        if row["Filename"] != f"{row['SubjectID']}_{row['Vertebra']}.nii.gz":
            raise ValueError(f"Inconsistent patch identifier: {row['Filename']}")
    files = {path.name for path in directory.glob("*.nii.gz")}
    missing = set(names) - files
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing patches including {min(missing)}")
    return names, sorted(files - set(names))


@torch.inference_mode()
def extract(model, names, args, output):
    output.mkdir(exist_ok=True)
    loader = DataLoader(Patches(args.patches, names), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=args.device.startswith("cuda"))
    arrays = {key: np.empty((len(names), width), dtype=np.float32)
              for key, width in WIDTHS.items()}
    start = 0
    for batch in loader:
        stop = start + len(batch)
        x = model.layer0(batch.to(args.device, non_blocking=True))
        for key in WIDTHS:
            x = getattr(model, key)(x)
            arrays[key][start:stop] = x.mean(dim=(2, 3, 4)).cpu().numpy()
        start = stop
        if start % (args.batch_size * 25) == 0 or start == len(names):
            print(f"Extracted {start}/{len(names)}", flush=True)
    for key, array in arrays.items():
        if start != len(names) or not np.isfinite(array).all():
            raise ValueError(f"Incomplete or nonfinite features in {key}")
        np.save(output / f"{key}.npy", array)
    with (output / "metadata.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row_index", "SubjectID", "Vertebra", "Filename"])
        for index, name in enumerate(names):
            subject, level = name.removesuffix(".nii.gz").rsplit("_", 1)
            writer.writerow([index, subject, level, name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--patches", type=Path, default=DATA / "patches_arbitary_sized")
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "survival_outputs/extracted_features")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Cache directory already exists. Use a new --output to regenerate.")
    names, extras = manifest(args.labels, args.patches)
    model = load_seresnet50(args.checkpoint, args.device)
    print(f"Loaded {args.checkpoint} on {args.device}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Publish both sets together only after every array has passed validation.
    with TemporaryDirectory(dir=args.output.parent) as temp:
        cache = Path(temp)
        extract(model, names, args, cache)
        if extras:
            extract(model, extras, args, cache / "unlisted")
        digest = hashlib.sha256()
        with args.checkpoint.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        config = dict(vars(args), checkpoint_sha256=digest.hexdigest(), layers=WIDTHS,
                      listed=len(names), unlisted=len(extras), pooling="global average",
                      preprocessing="NIfTI native axes, clip [-100,1000] HU, scale [0,1], trilinear 47^3 align_corners=False")
        (cache / "extraction_config.json").write_text(json.dumps(config, default=str, indent=2))
        cache.rename(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
