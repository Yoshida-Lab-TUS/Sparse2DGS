from pathlib import Path
import yaml

root = Path(__file__).resolve().parents[1]
config = yaml.safe_load((root / "MVS/config.yaml").read_text())

config["dataset"]["path"] = str(root / "datasets/custom")
config["CLMVSNet"]["ckpt_path"] = str(
    root / "MVS/CLMVSNet/pretrained_model/model.ckpt"
)

output = root / "outputs/mvs_custom.yaml"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(yaml.safe_dump(config, sort_keys=False))

print("設定を保存しました:", output)