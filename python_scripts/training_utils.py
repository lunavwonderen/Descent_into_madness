"""
Shared helper functions for training and using our models.

Used by both the feedforward replication and the FT-Transformer, so both models are
saved and loaded in exactly the same way.

For now this file only holds saving and loading. The other shared helpers (train_model,
predict_proba, evaluate, the threshold and metric functions, run_cv) will be added here
later, once both model notebooks are final.

    save_model(model, path, model_args, info)   weights + rebuild settings (.pt), results (.json)
    load_model(path, model_class, device)        rebuild the model and load its weights
"""

import json
from pathlib import Path
from typing import Optional, Tuple, Type, Union

import torch


def _info_path(model_path: Path) -> Path:
    """'outputs/ft_transformer_8020.pt' -> 'outputs/ft_transformer_8020_results.json'."""
    return model_path.with_name(model_path.stem + "_results.json")


def save_model(
    model: torch.nn.Module,
    path: Union[str, Path],
    model_args: dict,
    info: Optional[dict] = None,
) -> None:
    """Save a trained model so it can be rebuilt later without the training notebook.

    Writes two files:
        <name>.pt            the learned weights + model_args (everything needed to rebuild
                             the model's shape)
        <name>_results.json  info, as readable text (optional): settings, best epoch,
                             threshold, validation metrics, column names, ...

    Args:
        model:       the trained network.
        path:        where to save the weights, e.g. "outputs/ft_transformer_8020.pt".
        model_args:  the arguments the model class needs to rebuild the same shape. They are
                     passed to the class again by load_model(). A nested "model_kwargs"
                     dictionary is unpacked as well. Examples:
                       FT-Transformer: {"n_cont_features": 55, "cat_cardinalities": [...],
                                        "d_out": 1,
                                        "model_kwargs": FTTransformer.get_default_kwargs()}
                       Feedforward:    {"n_inputs": len(feature_cols), "n_hidden": 500,
                                        "n_layers": 5, "init": "xavier"}
        info:        optional dictionary with results and settings. Include
                     "threshold" (chosen on validation) and "columns" (the name of every
                     input column, per input), because the test and the SHAP analysis need them.

    The .pt file has the same layout as the FT-Transformer checkpoint saved before this function
    existed ({"state_dict": ..., plus the model arguments}), so older files still load.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if "state_dict" in model_args:
        raise ValueError("model_args must not contain the key 'state_dict'.")

    checkpoint = {"state_dict": model.state_dict(), **model_args}
    torch.save(checkpoint, path)

    if info is not None:
        with open(_info_path(path), "w") as f:
            json.dump(info, f, indent=2)

    print(f"Saved {path}" + (f" and {_info_path(path).name}" if info is not None else ""))


def load_model(
    path: Union[str, Path],
    model_class: Type[torch.nn.Module],
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, Optional[dict]]:
    """Rebuild a saved model and load its weights.

    Args:
        path:         the .pt file written by save_model() (or by the FT-Transformer's
                      original save cell, which uses the same layout).
        model_class:  the class to rebuild, e.g. FTTransformer or FeedForward. It is called
                      with the saved model arguments.
        device:       where to put the model. Default: GPU if available, else CPU.

    Returns:
        model: in evaluation mode (dropout off), on `device`.
        info:  the contents of <name>_results.json, or None if that file does not exist.
    """
    path = Path(path)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(path, map_location=device)
    model_args = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    model_args.update(model_args.pop("model_kwargs", {}))   # unpack nested settings (FT-Transformer)

    model = model_class(**model_args).to(device)               # empty model with the same shape
    model.load_state_dict(checkpoint["state_dict"])           # pour the saved weights in
    model.eval()                                               # prediction mode: dropout off

    info = None
    if _info_path(path).exists():
        with open(_info_path(path)) as f:
            info = json.load(f)

    return model, info
