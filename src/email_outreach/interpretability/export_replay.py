"""Export fitted networks, histories and decisions for all interpretability notebooks."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from joblib import Parallel, delayed, parallel_config

from email_outreach.experiment_utils.experiment_constants import get_test_folder_path
from email_outreach.interpretability.replay_data import OUTPUT, replay_folder
from email_outreach.sae_based_mab.abstract_mab import iter_test_cases
from email_outreach.sae_based_mab.config import (
    ContextualBanditMetrics,
    ContextualBanditWithAutoencoderConfig,
)
from email_outreach.sae_based_mab.dataset import AutoencoderDataset
from email_outreach.sae_based_mab.sae_based_mab import ContextualBanditWithAutoencoder


class RecordedBandit(ContextualBanditWithAutoencoder):
    """Observe one replay without changing the model inputs or sampling again."""

    def predict(self, data: AutoencoderDataset) -> list[ContextualBanditMetrics]:
        if len(data) != 1:
            raise ValueError("Record one held-out campaign per fit")
        self.users = np.sort(data.mailshot_user_indices(data.mailshot_ids[0]))
        self.open_stage = np.full(len(self.users), -1, dtype=np.int32)
        self.positive: list[np.ndarray] = []
        self.negative: list[np.ndarray] = []
        self.alpha: list[float] = []
        self.beta: list[float] = []
        self.scores: list[np.ndarray] = []
        return super().predict(data)

    def record(self, test: AutoencoderDataset):
        metrics = self.predict(test)
        eligible = [metrics[i] for i in self.users]
        arrays = dict(
            recipient=self.users,
            phi=self.phi_score.numpy()[self.users],
            p_mean=self.influence_statistics[0].numpy(),
            p_var=(4 * self.influence_statistics[1]).numpy(),
            delay_minutes=test._time_to_open[test.mailshot_ids[0]]
            .reindex(self.users)
            .to_numpy(),
            send_stage=np.array([m.stage for m in eligible], dtype=np.int32),
            open_stage=self.open_stage,
            eventual_open=np.array([bool(m.opened) for m in eligible]),
            sample=np.array([m.prediction for m in eligible]),
            alpha=np.array(self.alpha),
            beta=np.array(self.beta),
            z_pos=np.stack(self.positive),
            z_neg=np.stack(self.negative),
            score=np.stack(self.scores),
        )
        return metrics, arrays

    def history(self):
        """One bit per send/open, columns in the original network order."""
        train = self._train
        user_ids = np.empty(train.num_users, dtype=np.int64)
        for user, column in train.user_id_mapper.items():
            user_ids[column] = user
        return dict(
            user_ids=user_ids,
            mailshot_ids=np.asarray(train.mailshot_ids),
            sends=np.packbits(train.sends.astype(bool), axis=1),
            opens=np.packbits(train.opens.astype(bool), axis=1),
            phi=self.phi_score.numpy(),
            phi_uniform=train.opens.sum(axis=0, dtype=np.float64)
            / train.sends.sum(axis=0),
        )

    def feedback_logits(self, results, sent_indices):
        pos, neg = super().feedback_logits(results, sent_indices)
        # 'results' is updated in place after selection. Record first visibility now.
        visible = results.numpy()[self.users] != 0
        self.open_stage[visible & (self.open_stage == -1)] = len(self.positive)
        self.positive.append(pos.numpy()[self.users])
        self.negative.append(neg.numpy()[self.users])
        return pos, neg

    def calculate_s_revised(self, phi, p, f, scheduler_args):
        score = super().calculate_s_revised(phi, p, f, scheduler_args)
        self.alpha.append(self.alpha_scheduler(scheduler_args))
        self.beta.append(self.beta_scheduler(scheduler_args))
        self.scores.append(score.numpy()[self.users])
        return score


def export_replay(
    sender_id: int,
    version: str,
    split_size: int,
    campaign: int,
    repetition: int,
    seed: int,
    output: Path,
) -> None:
    root = get_test_folder_path(sender_id, RecordedBandit.MODEL_NAME, version)
    run = root / f"exp_{campaign}_{repetition}"
    config = ContextualBanditWithAutoencoderConfig.from_json_file(run)
    if not (
        config.negative_feedback_params["double_sae"]
        and not config.f_params["naive_f"]
        and config.s_params["revised_s"]
        and config.p_type == "var"
    ):
        raise ValueError(
            "Recording requires dual-channel inference and revised scoring with variance influence"
        )
    destination = replay_folder(campaign, repetition, sender_id, version, output)
    history_path = destination.parent / "history.npz"
    metadata = dict(
        sender_id=sender_id,
        version=version,
        split_size=split_size,
        campaign=campaign,
        repetition=repetition,
        seed=seed,
        config=config.to_dict(),
    )
    if destination.exists():
        if not history_path.exists() or not all(
            (destination / name).is_file()
            for name in ("positive_sae.pt", "negative_sae.pt", "replay.npz")
        ):
            raise ValueError(f"Incomplete recording: {destination}")
        with np.load(destination / "replay.npz") as data:
            saved = json.loads(data["metadata"].item())
            if not saved["archive_match"] or any(
                saved[key] != value for key, value in metadata.items()
            ):
                raise ValueError(f"Incompatible existing recording: {destination}")
        print(f"Already recorded {destination}", flush=True)
        return
    print(f"Recording {run.name} with seed {seed}", flush=True)
    model, test = RecordedBandit.fit_test_campaign(
        sender_id, config, split_size - campaign + 1, seed
    )
    metrics, arrays = model.record(test)
    metadata.update(
        mailshot_id=int(test.mailshot_ids[0]),
        population=test.num_users,
        delay_seed=test.seed,
        threads=torch.get_num_threads(),
        archive_match=metrics == ContextualBanditMetrics.from_csv_gz(run),
    )
    if not metadata["archive_match"]:
        raise RuntimeError(
            f"Replay differs from {run}. Check the original test split size, "
            "worker thread count and numerical environment before retrying."
        )
    destination.parent.mkdir(exist_ok=True, parents=True)
    # Publish only complete recordings. Concurrent repetitions must share
    # identical history columns, even when two workers finish together.
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp)
        history = model.history()
        if not history_path.exists():
            np.savez(staging / "history.npz", **history)
            try:
                history_path.hardlink_to(staging / "history.npz")
            except FileExistsError:
                pass
        with np.load(history_path) as saved:
            if any(not np.array_equal(saved[k], v) for k, v in history.items()):
                raise ValueError(f"Inconsistent campaign history: {history_path}")
        folder = staging / destination.name
        folder.mkdir()
        torch.save(model.autoencoder.state_dict(), folder / "positive_sae.pt")
        torch.save(model.negative_autoencoder.state_dict(), folder / "negative_sae.pt")
        np.savez(folder / "replay.npz", metadata=json.dumps(metadata), **arrays)
        folder.rename(destination)
    print(f"Verified and saved {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sender-id", type=int, default=1)
    parser.add_argument("--version", default="full_model")
    parser.add_argument(
        "--split-size", type=int, default=10, help="Original test split size"
    )
    parser.add_argument(
        "--campaigns", nargs="+", type=int, default=[1], help="One-based test indices"
    )
    parser.add_argument(
        "--repetitions",
        nargs="+",
        type=int,
        default=[0],
        help="Zero-based repetition indices",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Torch threads per fit (match test worker)",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--n-jobs", "--n_jobs", type=int, default=2)
    parser.add_argument(
        "--all", action="store_true", help="All campaigns and ten repetitions"
    )
    args = parser.parse_args()
    if args.all:
        args.campaigns = range(1, args.split_size + 1)
        args.repetitions = range(10)
    if args.n_jobs < 1:
        parser.error("The worker count must be positive")
    if not all(1 <= i <= args.split_size for i in args.campaigns):
        parser.error("Campaign indices must be between 1 and the test split size")
    if min(args.repetitions) < 0:
        parser.error("Repetition indices start at zero")
    if args.threads < 1:
        parser.error("The thread count must be positive")
    cases = [
        (c, r, seed)
        for c, r, seed in iter_test_cases(args.split_size, max(args.repetitions) + 1)
        if c in args.campaigns and r in args.repetitions
    ]
    torch.set_num_threads(args.threads)
    with parallel_config(backend="loky", inner_max_num_threads=args.threads):
        Parallel(n_jobs=min(args.n_jobs, len(cases)), verbose=10)(
            delayed(export_replay)(
                args.sender_id, args.version, args.split_size, c, r, seed, args.output
            )
            for c, r, seed in cases
        )


if __name__ == "__main__":
    main()
