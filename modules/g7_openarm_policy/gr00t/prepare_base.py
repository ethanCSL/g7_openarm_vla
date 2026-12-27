"""Downloads GR00T N1.7 and makes it load without the gated nvidia/Cosmos-Reason2-2B.

    uv run python .../gr00t/prepare_base.py ~/models/gr00t-n1.7      (in Isaac-GR00T)

GR00T's own weights are open and contain its vision-language part. Only the settings and the
tokenizer of that part are looked up under the name in config.json, which is a gated page.
Cosmos-Reason2-2B is a fine-tuned Qwen3-VL-2B-Instruct, whose page is open and which GR00T's
code accepts as well, so that name is written instead. Loading fails if a weight does not fit.

With access to the gated page: --backbone nvidia/Cosmos-Reason2-2B, here and in finetune.py.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

OPEN_BACKBONE = "Qwen/Qwen3-VL-2B-Instruct"


def rename(folder: Path, backbone: str) -> None:
    for name in ("config.json", "processor_config.json"):
        path = folder / name
        data = json.loads(path.read_text())
        place = data if "model_name" in data else data["processor_kwargs"]
        place["model_name"] = backbone
        path.unlink()  # may be a link into the download cache
        path.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path, help="needs 7 GB")
    parser.add_argument("--backbone", default=OPEN_BACKBONE)
    args = parser.parse_args()
    snapshot_download("nvidia/GR00T-N1.7-3B", local_dir=args.folder)
    rename(args.folder, args.backbone)
    print(f"{args.folder} is ready")
