"""Resolves model name → CameraBase subclass and instantiates from config."""

from camrec.cameras.base import CameraBase

_REGISTRY: dict[str, type[CameraBase]] = {}


def register(model_name: str):
    def decorator(cls):
        _REGISTRY[model_name] = cls
        return cls
    return decorator


def build(cam_cfg: dict) -> CameraBase:
    """Instantiate a camera from a merged (model + instance) config dict.

    The 'class_path' field in the model config is used to look up the class.
    Falls back to model name registry if class_path is absent.
    """
    class_path = cam_cfg.get("class_path")
    if class_path:
        module_path, class_name = class_path.rsplit(".", 1)
        import importlib
        mod = importlib.import_module(module_path)
        cls = getattr(mod, class_name)
    else:
        model = cam_cfg.get("model")
        if model not in _REGISTRY:
            raise ValueError(f"Unknown camera model '{model}' and no class_path set")
        cls = _REGISTRY[model]

    return cls(**cam_cfg)
