"""Read verified full-model recordings without accessing the experiment folders."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import torch

from email_outreach.sae_based_mab.sae import ShallowAutoencoder
from email_outreach.utils.constants import ROOT_FOLDER

OUTPUT = ROOT_FOLDER / "interpretability" / "data"


def replay_folder(
    campaign, repetition, sender_id=1, version="full_model", output=OUTPUT
):
    return (
        Path(output)
        / str(sender_id)
        / version
        / f"campaign_{campaign:02d}"
        / f"rep_{repetition:02d}"
    )


class State(NamedTuple):
    remaining: np.ndarray
    opened: np.ndarray
    outstanding: np.ndarray


class Factors(NamedTuple):
    f: np.ndarray
    pi: np.ndarray
    u: np.ndarray


@dataclass
class Replay:
    """One fitted policy. Audience positions map to training columns via recipient."""

    folder: Path
    meta: dict
    data: dict[str, np.ndarray]

    @property
    def config(self):
        return self.meta["config"]

    @property
    def batch_size(self) -> int:
        return int(np.count_nonzero(self.data["send_stage"] == 0))

    def history(self) -> dict[str, np.ndarray]:
        """Unpack the shared training history, including users outside the audience."""
        with np.load(self.folder.parent / "history.npz", allow_pickle=False) as archive:
            history = dict(archive)
        population = self.meta["population"]
        if len(history["user_ids"]) != population or not np.array_equal(
            history["phi"][self.data["recipient"]], self.data["phi"]
        ):
            raise ValueError(f"History does not match {self.folder}")
        for key in ("opens", "sends"):
            history[key] = np.unpackbits(history[key], axis=1, count=population)
        return history

    def network(self, channel: Literal["positive", "negative"]) -> ShallowAutoencoder:
        """Restore a frozen CPU network, preserving the notebook's random state."""
        if channel not in ("positive", "negative"):
            raise ValueError("Choose positive or negative")
        with torch.random.fork_rng(devices=[]):
            network = ShallowAutoencoder(
                n=self.meta["population"],
                d=self.config["d"],
                dropout_p=self.config["dropout"],
                legacy=self.config["legacy_sae"],
            )
        path = self.folder / f"{channel}_sae.pt"
        network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return network.requires_grad_(False).eval()

    def state(self, stage: int) -> State:
        """Pre-decision masks in eligible audience order, including the final ranking."""
        if not 0 <= stage <= self.config["num_splits"]:
            raise IndexError(f"Invalid decision stage {stage}")
        sent = self.data["send_stage"] < stage
        observed = self.data["open_stage"]
        opened = (observed >= 0) & (observed <= stage)
        return State(~sent, opened, sent & ~opened)

    def inputs(self, stage: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand the two observed channels to the full input dimension."""
        _, opened, outstanding = self.state(stage)
        inputs = torch.zeros(2, self.meta["population"])
        inputs[0, self.data["recipient"][opened]] = 1
        inputs[1, self.data["recipient"][outstanding]] = 1
        return inputs[0], inputs[1]

    def factors(self, stage: int) -> Factors:
        """Reconstruct f, pi and u in audience order at the original precision."""
        if not 0 <= stage <= self.config["num_splits"]:
            raise IndexError(f"Invalid decision stage {stage}")
        d = self.data
        rho = self.config["negative_feedback_params"]["negative_feedback_ratio"]
        gamma = self.config["f_params"]["f_confidence"]
        pos = torch.from_numpy(d["z_pos"][stage])
        neg = torch.from_numpy(d["z_neg"][stage])
        alpha, beta = float(d["alpha"][stage]), float(d["beta"][stage])
        f = torch.sigmoid(((1 - rho) * pos - rho * neg) * gamma)
        pi = alpha * torch.from_numpy(d["phi"]) + (1 - alpha) * f
        u = beta * torch.from_numpy(d["p"]) + (1 - beta)
        torch.testing.assert_close(
            pi * u, torch.from_numpy(d["score"][stage]), rtol=1e-6, atol=1e-8
        )
        return Factors(f.numpy(), pi.numpy(), u.numpy())


def verified_prediction_error(meta: dict, array_names: list[str]) -> float:
    """Return the measured score error, or infinity for an unverified recording."""
    if meta["archive_match"]:
        return 0.0
    verification = meta.get("prediction_verification", {})
    error = verification.get("max_abs_error", 0.0)
    atol = verification.get("atol", 0.0)
    if "replay_sample" in array_names and math.isfinite(atol) and 0 < error <= atol:
        return error
    return math.inf


def load_replay(
    campaign: int, repetition: int, *, sender_id=1, version="full_model", output=OUTPUT
) -> Replay:
    """Load one replay. History and network weights are read only on request."""
    folder = replay_folder(campaign, repetition, sender_id, version, output)
    with np.load(folder / "replay.npz", allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        identity = (
            meta["sender_id"],
            meta["version"],
            meta["campaign"],
            meta["repetition"],
        )
        if identity != (sender_id, version, campaign, repetition) or not math.isfinite(
            verified_prediction_error(meta, archive.files)
        ):
            raise ValueError(f"Unexpected or unverified replay in {folder}")
        data = {k: archive[k] for k in archive.files if k != "metadata"}
    # Both influence measures cover the whole population on disk. Align them
    # to the eligible audience just like the recorded logits and scores.
    for key in ("p_mean", "p_var"):
        data[key] = data[key][data["recipient"]]
    data["p"] = data["p_var"]
    return Replay(folder, meta, data)
