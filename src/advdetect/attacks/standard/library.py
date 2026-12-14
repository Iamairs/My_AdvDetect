"""Library-based attacks, following Iamairs/CCDE-ID_AdvDetect's factory."""
from __future__ import annotations

import torch
import torchattacks


class _ImageCW(torchattacks.CW):
    """Use finite tanh coordinates and exclude the true class from the competitor."""

    def inverse_tanh_space(self, images):
        edge = 1 - torch.finfo(images.dtype).eps
        return torch.atanh((2 * images - 1).clamp(-edge, edge))

    def f(self, outputs, labels):
        selected = outputs.gather(1, labels[:, None]).squeeze(1)
        others = outputs.scatter(1, labels[:, None], -torch.inf).amax(1)
        margin = others - selected if self.targeted else selected - others
        return margin.clamp_min(-self.kappa)


def build_attack(model, config: dict):
    name = config["name"].lower()
    norm = config.get("norm", "Linf")
    if name in {"deepfool", "cw"}:
        steps = int(config["steps"])
        if norm != "L2" or "epsilon" in config or steps < 1:
            raise ValueError(f"{name} requires L2, positive steps, and no fixed epsilon")
        if name == "deepfool":
            overshoot = float(config["overshoot"])
            if overshoot <= 0:
                raise ValueError("DeepFool requires a positive overshoot")
            return torchattacks.DeepFool(model, steps=steps, overshoot=overshoot)
        c, lr, kappa = (float(config[key]) for key in ("c", "lr", "kappa"))
        if min(c, lr) <= 0 or kappa < 0:
            raise ValueError("CW requires positive c and lr and nonnegative kappa")
        return _ImageCW(model, c=c, lr=lr, kappa=kappa, steps=steps)

    epsilon = float(config["epsilon"])
    if not 0 < epsilon <= 1:
        raise ValueError("epsilon must be in (0, 1] for raw [0, 1] inputs")
    if norm != "Linf":
        raise ValueError(f"{name} requires an L-infinity budget")
    if name == "fgsm":
        return torchattacks.FGSM(model, eps=epsilon)
    if name in {"pgd", "bim"}:
        steps, alpha = int(config["steps"]), float(config["step_size"])
        if steps < 1 or alpha <= 0:
            raise ValueError(f"{name} requires positive steps and step_size")
        if name == "bim":
            return torchattacks.BIM(model, eps=epsilon, alpha=alpha, steps=steps)
        return torchattacks.PGD(model, eps=epsilon, alpha=alpha, steps=steps,
                                random_start=bool(config.get("random_start", True)))
    if name == "autoattack":
        if config.get("version", "standard") != "standard":
            raise ValueError("Use AutoAttack standard for the initial reproduction")
        attack = torchattacks.AutoAttack(model, norm="Linf", eps=epsilon,
                                        version="standard", n_classes=int(config.get("n_classes", 10)),
                                        seed=int(config.get("seed", 42)), verbose=bool(config.get("verbose", False)))
        if "steps" in config:
            steps = int(config["steps"])
            if steps < 1:
                raise ValueError("AutoAttack requires positive component steps")
            # torchattacks 3.5.1 constructs APGD, APGDT and FAB with 10 steps.
            # Keep legacy defaults unless the experiment explicitly sets steps.
            for component in attack._autoattack.attacks[:3]:
                component.steps = steps
        return attack
    raise ValueError(f"Unknown standard attack: {name}")
