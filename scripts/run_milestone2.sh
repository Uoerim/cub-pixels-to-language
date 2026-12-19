#!/usr/bin/env bash
# Milestone 2 end-to-end run on a single GPU (Colab / Kaggle T4: ~25 minutes).
# Run from the repository root:  bash scripts/run_milestone2.sh
set -euo pipefail
export MPLCONFIGDIR="$PWD/outputs/.matplotlib" HF_HOME="$PWD/.cache/huggingface"
DRIVE_URL="https://drive.google.com/drive/folders/10pyKKj_dRPa58NYPlg7gMpOW_TFn5dON"
P="python -m src.cli"
EPOCHS_FLAG="${EPOCHS:+--epochs $EPOCHS}"   # e.g. EPOCHS=3 bash scripts/run_milestone2.sh for a quicker run

python -m pip install -q "datasets>=4.0" "mlflow>=3.0" pyyaml gdown
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# 1. Milestone 1 encoder (selected classifier) from the team Drive folder
if [ ! -f artifacts/models/transfer_tuned.pth ]; then
  mkdir -p artifacts
  gdown --folder "$DRIVE_URL" -O artifacts/drive --quiet || true
  found=$(find artifacts/drive -name transfer_tuned.pth | head -1)
  [ -n "$found" ] || { echo "Upload transfer_tuned.pth to artifacts/models/ and rerun."; exit 1; }
  mkdir -p artifacts/models && cp "$found" artifacts/models/transfer_tuned.pth
fi

# 2. Decode every image once; cache colour crops and frozen encoder features
[ -f outputs/cache/cache_info.json ] || $P prepare --config configs/prepare.yaml

# 3. Train (colorization: 3 encoder variants; captioning: 2 decoders)
for cfg in color_unet color_unet_frozen color_unet_imagenet; do
  [ -f outputs/colorization/$cfg/checkpoints/best_$cfg.pth ] || $P train --task colorization --config configs/$cfg.yaml $EPOCHS_FLAG
done
for cfg in caption_transformer caption_lstm; do
  dir=outputs/captioning/${cfg#caption_}
  [ -f $dir/checkpoints/best_$cfg.pth ] || $P train --task caption --config configs/$cfg.yaml $EPOCHS_FLAG
done

# 4. Evaluate on the full official test split + baselines
for cfg in color_unet color_unet_frozen color_unet_imagenet; do
  $P evaluate --task colorization --checkpoint outputs/colorization/$cfg/checkpoints/best_$cfg.pth
done
$P evaluate --task caption --checkpoint outputs/captioning/transformer/checkpoints/best_caption_transformer.pth --beam_size 3
$P evaluate --task caption --checkpoint outputs/captioning/lstm/checkpoints/best_caption_lstm.pth --beam_size 3
$P baseline --task caption --split test

# 5. Export final models and the end-to-end demo
cp outputs/colorization/color_unet/checkpoints/best_color_unet.pth artifacts/models/colorization_unet.pth
cp outputs/colorization/color_unet_frozen/checkpoints/best_color_unet_frozen.pth artifacts/models/colorization_unet_frozen.pth
cp outputs/colorization/color_unet_imagenet/checkpoints/best_color_unet_imagenet.pth artifacts/models/colorization_unet_imagenet.pth
cp outputs/captioning/transformer/checkpoints/best_caption_transformer.pth artifacts/models/caption_transformer.pth
cp outputs/captioning/lstm/checkpoints/best_caption_lstm.pth artifacts/models/caption_lstm.pth
python - <<'EOF'
from pathlib import Path
from datasets import load_dataset
test = load_dataset("Multimodal-Fatima/CUB_test", split="test", cache_dir=".cache/huggingface/datasets", revision="82447a42c5e05c7fe21cd36accfdf399148e8668")
Path("outputs/demo").mkdir(parents=True, exist_ok=True)
for i in (0, 1000, 2500, 4000):
    test[i]["image"].convert("RGB").save(f"outputs/demo/test_{i}.png")
EOF
for i in 0 1000 2500 4000; do $P demo --image outputs/demo/test_$i.png; done
$P predict --task caption --checkpoint artifacts/models/caption_transformer.pth --image outputs/demo/test_0.png
$P predict --task colorization --checkpoint artifacts/models/colorization_unet.pth --image outputs/demo/test_0.png

# 6. Bundle results (no caches) for the report; models go to Drive
python - <<'EOF'
import zipfile
from pathlib import Path
with zipfile.ZipFile("m2_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for path in Path("outputs").rglob("*"):
        if path.is_file() and "cache" not in path.parts and path.suffix not in {".pth", ".tmp", ".npy"} and "mlartifacts" not in path.parts:
            z.write(path)
    if Path("outputs/mlflow.db").exists():
        z.write("outputs/mlflow.db")
with zipfile.ZipFile("m2_models.zip", "w") as z:
    for path in Path("artifacts/models").glob("*.pth"):
        z.write(path)
print("Download m2_results.zip and m2_models.zip")
EOF
