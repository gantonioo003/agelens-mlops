"""Operational comparison of two frozen under-18 cutoffs on one research head."""
import os
from tempfile import TemporaryDirectory

import torch

from agelens.age_mlp import setup_torch
from agelens.band_head import BandMLP
from agelens.farl import encode
from services.inference.deployment import serving_checkpoint
from services.inference.model import Engine, decode_image, read_json


def make_engine(root):
    variant = os.getenv("AGELENS_DEMO_MODEL", "combined")
    if variant == "combined":
        return CombinedEngine(root)
    if variant == "r0":
        return Engine(root)
    raise ValueError("Unknown deployment model")


class CombinedEngine(Engine):
    def __init__(self, root):
        setup_torch("cpu", 4)
        self.protocol = read_json(root / "configs/protocol-v1.json")
        self.ref = read_json(root / "configs/deployment-combined.json")
        self.version = self.ref["version"]
        self.cutoffs = self.ref["cutoffs"]
        with TemporaryDirectory(dir=root / "runtime") as temp:
            path = serving_checkpoint(root, self.ref, temp)
            state = torch.load(path, weights_only=True, map_location="cpu")
        self.head = BandMLP().eval().requires_grad_(False)
        self.head.load_state_dict(state["model"], strict=True)
        self.load_backbone(root)

    def metadata(self):
        return {**super().metadata(), "score_direction": "sum_of_bands_below_18",
                "cutoffs_under_18": self.cutoffs}

    @torch.inference_mode()
    def predict(self, data, content_type):
        with decode_image(data, content_type) as image:
            features = encode(self.encoder, self.preprocess(image).unsqueeze(0))
        age_logits, bands = self.head.joint_logits(torch.as_tensor(features))
        age = float((age_logits.softmax(1) * torch.arange(age_logits.shape[1])).sum())
        score = float(bands.softmax(1)[:, :3].sum())
        if not (0 <= age <= 101 and 0 <= score <= 1):
            raise ValueError("Invalid combined model prediction")
        choices = {key: {"cutoff": cut, "estimated_under_age": score >= cut}
                   for key, cut in self.cutoffs.items()}
        point = {"score": score, **choices["utk_cal"], "policy": "utk_cal", "policies": choices}
        return {"age_estimate_years": age, "thresholds": {"18": point}, "model": self.metadata()}
