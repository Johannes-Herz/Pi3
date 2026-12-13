"""Pick Pi3 or Pi4 from the config: `python videodepth/infer.py model=pi4`."""
from omegaconf import DictConfig


def load_model(hydra_cfg: DictConfig):
    name = hydra_cfg.get("model", "pi3")
    if name == "pi4":
        from pi4 import Pi4  # pip install -e <your Pi4 fork>
        path = hydra_cfg.pi4.pretrained_model_name_or_path
        model = Pi4.from_pretrained(path)
    elif name == "pi3":
        from pi3.models.pi3 import Pi3
        path = hydra_cfg.pi3.pretrained_model_name_or_path
        model = Pi3.from_pretrained(path)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model.to(hydra_cfg.device).eval(), name, path
