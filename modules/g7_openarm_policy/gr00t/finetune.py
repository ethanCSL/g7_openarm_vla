"""Fine-tunes GR00T N1.7 on a dataset of `scripts/policy.py convert`. Runs in GR00T's environment.

    cd Isaac-GR00T
    uv run python .../gr00t/finetune.py --base ~/models/gr00t-n1.7 --data .../nut/train \
        --out ~/models/nut --fit 40

--fit is the graphics memory in GB:

    40   as NVIDIA does it: the whole action head, AdamW, 32-bit
    24   the whole action head, but the frozen part in 16-bit and Adafactor
    12   the frozen part in 16-bit, Adafactor, and of the action head only the encoders and
         decoder of states and actions, plus a small addition to every layer of the rest (LoRA)
         that is added into the weights when a checkpoint is saved

This is GR00T's gr00t/experiment/launch_finetune.py with those changes; all its options work
here too, e.g. --max-steps 5000 --learning-rate 5e-5 --global-batch-size 16. The cameras and
kinds of action are chosen in g7_modality.py. A checkpoint is served by GR00T's own
gr00t/eval/run_gr00t_server.py, whatever --fit was.
"""

import argparse
import os
import runpy
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from prepare_base import OPEN_BACKBONE

DEFAULTS = {
    40: {"global-batch-size": 32},
    24: {"global-batch-size": 16, "gradient-accumulation-steps": 2},
    12: {"global-batch-size": 4, "gradient-accumulation-steps": 8},
}
LORA_LAYERS = ["to_q", "to_k", "to_v", "to_out.0", "net.0.proj", "net.2"]


def add_lora(head: torch.nn.Module, rank: int) -> None:
    from peft import LoraConfig, inject_adapter_in_model

    head.requires_grad_(False)
    settings = LoraConfig(r=rank, lora_alpha=rank, target_modules=LORA_LAYERS)
    inject_adapter_in_model(settings, head)


def merged(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The weights as if the additions had always been in them: names as in the base model."""
    from peft.tuners.lora import LoraLayer

    # On the processor: the graphics memory is full.
    added = {
        name: layer.get_delta_weight("default").detach().float().cpu()
        for name, layer in model.named_modules()
        if isinstance(layer, LoraLayer)
    }
    weights = {}
    for name, value in model.state_dict().items():
        if ".lora_" in name:
            continue
        layer, _, what = name.rpartition(".base_layer.")
        value = value.cpu()
        if layer and what == "weight":
            value = (value.float() + added[layer]).to(value.dtype)
        weights[f"{layer}.{what}" if layer else name] = value
    return weights


def shrink(model: torch.nn.Module, rank: int) -> None:
    """Frozen weights in 16-bit, trainable ones in 32-bit; ``rank`` > 0 adds LoRA."""
    if rank:
        add_lora(model.action_head.model, rank)
    for value in model.parameters():
        value.data = value.data.to(torch.float32 if value.requires_grad else torch.bfloat16)


def patch(fit: int, backbone: str, rank: int, out: Path) -> None:
    import gr00t.experiment.experiment as experiment
    from gr00t.experiment.trainer import Gr00tTrainer
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline

    run, create, save = experiment.run, Gr00tN1d7Pipeline._create_model, Gr00tTrainer._save

    def run_ours(config: Any) -> None:
        config.model.model_name = backbone
        if fit < 40:
            config.model.load_bf16 = True
            config.training.optim = "adafactor"
            config.model.tune_vlln = fit >= 24
        run(config)
        # Next to the weights as well, so that --out can be the --base of another run.
        shutil.copytree(out / "processor", out, dirs_exist_ok=True)
        if torch.cuda.is_available():
            print(f"graphics memory at most {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")

    def create_ours(self: Any) -> torch.nn.Module:
        model = create(self)
        if fit < 40:
            shrink(model, rank if fit < 24 else 0)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{count / 1e6:.0f} million trainable weights")
        return model

    def save_ours(self: Any, output_dir: Any = None, state_dict: Any = None) -> None:
        save(self, output_dir, merged(self.model))

    experiment.run = run_ours
    Gr00tN1d7Pipeline._create_model = create_ours
    if fit < 24:
        Gr00tTrainer._save = save_ours


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", type=Path, required=True, help="folder of prepare_base.py")
    parser.add_argument("--data", type=Path, required=True, nargs="+", help="train/ of a dataset")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit", type=int, choices=sorted(DEFAULTS), required=True)
    parser.add_argument("--rank", type=int, default=32, help="of LoRA, with --fit 12")
    parser.add_argument("--backbone", default=OPEN_BACKBONE)
    args, more = parser.parse_known_args()

    values = {
        "base-model-path": args.base.expanduser(),
        "dataset-path": os.pathsep.join(str(p.expanduser()) for p in args.data),
        "output-dir": args.out.expanduser(),
        "embodiment-tag": "NEW_EMBODIMENT",
        "modality-config-path": Path(__file__).resolve().with_name("g7_modality.py"),
        **DEFAULTS[args.fit],
    }
    given = {word.split("=")[0].removeprefix("--").replace("_", "-") for word in more}
    ours = [f"--{key}={value}" for key, value in values.items() if key not in given]
    patch(args.fit, args.backbone, args.rank, args.out.expanduser())
    sys.argv = ["launch_finetune.py", *ours, *more]
    runpy.run_module("gr00t.experiment.launch_finetune", run_name="__main__")


if __name__ == "__main__":
    main()
