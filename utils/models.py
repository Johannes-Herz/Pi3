"""Pick the model from the config: `python videodepth/infer.py model=pi4` (pi3, pi4 or pi4x-ba*)."""
from omegaconf import DictConfig


def load_model(hydra_cfg: DictConfig):
    name = hydra_cfg.get("model", "pi3")
    if name == "pi4":
        from pi4 import Pi4  # pip install -e <your Pi4 fork>
        path = hydra_cfg.pi4.pretrained_model_name_or_path
        model = Pi4.from_pretrained(path)
    elif name.startswith("pi4x-ba"):
        from pi4x.models import Pi4BA  # pi4 + bundle adjustment, from the tum-3dml-pi4 repo
        path = hydra_cfg.pi4.pretrained_model_name_or_path
        model = Pi4BA.from_pretrained(path, variant=name)
    elif name == "pi3":
        from pi3.models.pi3 import Pi3
        path = hydra_cfg.pi3.pretrained_model_name_or_path
        model = Pi3.from_pretrained(path)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model.to(hydra_cfg.device).eval(), name, path
