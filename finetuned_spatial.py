"""Extract a separate complete patch cache per outer fold."""
import argparse
import os
from pathlib import Path
import numpy as np
from extract_vertebral_features import Patches
import csv
import json
import torch
from extract_vertebral_features import DATA, LABELS, REPO_ROOT, extract, manifest, load_seresnet50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", type=int, choices=range(4))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    fold = args.fold
    base = Path(os.environ.get("MROS_BINARY_CHECKPOINT_DIR", DATA.parent / "data/checkpoints/MrOS_Prognostic_2026_NestedCV_outerloop"))
    path, = base.glob(f"20260331_*IF10SQ1*3468059_v2/Split{fold}/*.ckpt")
    split = LABELS.parent / LABELS.name.replace("clinical_censored_", "").replace("testsplit0", f"testsplit{fold}")
    with split.open() as f:
        train = {r["SubjectID"] for r in csv.DictReader(f, delimiter=";") if r["Split4"] == "Training"}
    with LABELS.open() as f:
        test = {r["SubjectID"] for r in csv.DictReader(f, delimiter=";") if int(r["Dataset"]) == fold}
    assert train and test and train.isdisjoint(test)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = load_seresnet50()
    weights = {k.removeprefix("backbone."): v for k,v in ck["state_dict"].items() if k.startswith("backbone.layer")}
    assert any(not torch.equal(p, weights[k]) for k,p in model.named_parameters())
    model.load_state_dict(weights, strict=True)
    args.patches = DATA / "patches_arbitary_sized"
    args.workers, args.batch_size = 4, 32
    names, _ = manifest(LABELS, args.patches)
    dest = REPO_ROOT / "survival_outputs/rsf_finetuned_3468059" / f"fold{fold}"
    src=json.loads((dest/'extraction_config.json').read_text())
    assert src['checkpoint']==str(path) and src['fold']==fold and src['train_subjects']==len(train)
    out=dest.parent.parent/'attention_finetuned'/f'cache{fold}'
    out.mkdir(exist_ok=True)
    model=model.to(args.device).eval()
    loader=torch.utils.data.DataLoader(Patches(args.patches,names),batch_size=32,num_workers=3,pin_memory=True)
    features=np.empty((len(names),27,1024),np.float16)
    with torch.inference_mode():
        for j,b in enumerate(loader):
            x=model.layer3(model.layer2(model.layer1(model.layer0(b.to(args.device)))))
            features[j*32:j*32+len(b)]=x.flatten(2).transpose(1,2).cpu().numpy()
            if j%50==0:print(fold,j,len(loader),flush=True)
    ref=np.load(dest/'layer3.npy')
    err=float(np.linalg.norm(features.mean(1,dtype=np.float32)-ref)/np.linalg.norm(ref))
    assert err<0.002 and np.isfinite(features).all()
    for i,chunk in enumerate(np.array_split(features,4)):
        np.save(out/f'part{i}.npy',chunk)
    src.update(relative_error=err,training_overlap=len(train&test),n_patches=len(names))
    (out/'verified.json').write_text(json.dumps(src,indent=2))
    print('verified',fold,err)

if __name__=='__main__':
    main()
