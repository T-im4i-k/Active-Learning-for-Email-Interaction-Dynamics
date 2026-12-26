import itertools
import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterSampler

from email_outreach.experiment_utils.experiment_constants import (
    EXPERIMENT_RESULTS_FOLDER_NAME, get_experiment_folder_path,
    get_test_folder_path)
from email_outreach.sae_based_mab.config import (
    ContextualBanditMetrics, ContextualBanditWithAutoencoderConfig)
from email_outreach.sae_based_mab.dataset import AutoencoderDataset
from email_outreach.sae_based_mab.metrics import (
    calculate_auc, calculate_recall_precision_at_quantiles)

from email_outreach.utils.common_utils import set_seed

logger = logging.getLogger(__name__)


def iter_test_cases(split_size: int, repetitions: int) -> Iterator[tuple[int, int, int]]:
    """Yield (one-based campaign, zero-based repetition, seed) in test order."""
    gen = np.random.default_rng(43)
    for repetition in range(repetitions):
        for campaign in range(1, split_size + 1):
            yield campaign, repetition, int(gen.integers(0, 2**32 - 1))


class AbstractContextualModel(ABC):
    MODEL_NAME: str = "contextual_bandit"

    def __init__(self, config):
        self.config = config
        self._train = None
        self._val = None

    @abstractmethod
    def fit(self, train: AutoencoderDataset, val: AutoencoderDataset | None = None) -> None:
        self._train = train
        self._val = val

    @abstractmethod
    def predict(self, data: AutoencoderDataset) -> list[ContextualBanditMetrics]:
        pass

    @classmethod
    def test(
        cls,
        sender_id: int,
        split_sizes: list[int],
        repetitions: int,
        version: str,
        n_jobs,
    ) -> None:
        if len(split_sizes) != 1:
            raise ValueError("Only one split size is allowed for this experiment.")

        split_size = split_sizes[0]
        experiments_folder = get_test_folder_path(
            sender_id=sender_id, model_name=cls.MODEL_NAME, version=version
        )
        config = ContextualBanditWithAutoencoderConfig.from_json_file(
            experiments_folder
        )

        Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(cls._run_single_test)(
                sender_id=sender_id,
                repetitions=repetitions,
                split_size=split_size,
                experiments_folder=experiments_folder,
                config=config,
                repetition=repetition,
                i=campaign - 1,
                current_split_size=split_size - campaign + 1,
                seed=seed,
            )
            for campaign, repetition, seed in iter_test_cases(split_size, repetitions)
        )

    @classmethod
    def fit_test_campaign(
        cls,
        sender_id: int,
        config: ContextualBanditWithAutoencoderConfig,
        current_split_size: int,
        seed: int,
    ) -> tuple[Self, AutoencoderDataset]:
        """Refit on the expanding history and return the unseen next campaign."""
        gen = np.random.default_rng(seed)
        set_seed(int(gen.integers(0, 2**32 - 1)))
        train, test, *_ = AutoencoderDataset.from_disk_data_split(
            sender_id,
            split_sizes=[1, current_split_size - 1],
            remove_users_below_n_opens=1,
            seed=int(gen.integers(0, 2**32 - 1)),
        )
        model = cls(config=config)
        # The held-out campaign must never determine when training stops.
        model.fit(train)
        return model, test

    @classmethod
    def _run_single_test(
        cls,
        sender_id,
        repetitions,
        split_size,
        experiments_folder,
        config,
        repetition,
        i,
        current_split_size,
        seed: int
    ):

        logger.info(
            f"Experiment {i + 1}/{split_size} - Repetition {repetition + 1}/{repetitions}"
        )
        model, test = cls.fit_test_campaign(sender_id, config, current_split_size, seed)
        metrics: list[ContextualBanditMetrics] = model.predict(test)

        current_folder = experiments_folder / (
            EXPERIMENT_RESULTS_FOLDER_NAME + f"_{i + 1}_{repetition}"
        )
        current_folder.mkdir(parents=True, exist_ok=True)
        logger.info(f"Current folder: {current_folder}. Saving results...")
        ContextualBanditMetrics.to_csv_gz(metrics, folder=current_folder)
        config.to_json_file(folder=current_folder)

    @classmethod
    def grid_search(
        cls,
        sender_id: int,
        split_sizes: list[int],
        version: str,
        param_grid: dict[str, list[Any]],
        n_samples: int | None = None,
        n_jobs: int = 8,
        random_state: int = 42,
    ) -> None:

        gen = np.random.default_rng(random_state)

        logger.info(
            f"Starting grid search for {cls.MODEL_NAME} with {len(param_grid)} parameters"
        )

        results_folder = get_experiment_folder_path(sender_id, cls.MODEL_NAME, version)
        test_folder = get_test_folder_path(
            sender_id=sender_id, model_name=cls.MODEL_NAME, version=version
        )

        results_folder.mkdir(parents=True, exist_ok=True)
        test_folder.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading dataset for sender_id {sender_id}...")
        datasets = AutoencoderDataset.from_disk_data_split(
            sender_id, split_sizes=split_sizes, remove_users_below_n_opens=1, seed=int(gen.integers(0, 2**32 - 1))
        )
        train, val = datasets[0], datasets[1]
        logger.info(
            f"Dataset loaded. Train size: {len(train.mails)}, Val size: {len(val.mails)}"
        )

        if n_samples is None:

            param_keys = list(param_grid.keys())
            param_combinations = list(itertools.product(*param_grid.values()))
            grid = [dict(zip(param_keys, combo)) for combo in param_combinations]
        else:
            grid = list(
                ParameterSampler(
                    param_grid, n_iter=n_samples, random_state=int(gen.integers(0, 2**32 - 1))
                )
            )

        logger.info(f"Evaluating {len(grid)} parameter combinations...")

        metadata = {
            "sender_id": sender_id,
            "model_name": cls.MODEL_NAME,
            "version": version,
            "split_sizes": split_sizes,
            "param_grid": param_grid,
            "n_samples": n_samples,
            "n_jobs": n_jobs,
            "random_state": random_state,
            "total_combinations": len(grid),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(results_folder / "grid_search_metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)

        t0 = time.time()

        seed_ = int(gen.integers(0, 2**32 - 1))
        results = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(cls._run_single_experiment)(
                cfg_dict, exp_number, train, val, results_folder, seed_
            )
            for exp_number, cfg_dict in enumerate(grid)
        )
        elapsed_time = time.time() - t0
        logger.info(f"Grid search completed in {elapsed_time:.1f} seconds")

        cls._save_grid_search_results(
            results, results_folder, test_folder, elapsed_time
        )

    @classmethod
    def _run_single_experiment(
        cls,
        cfg_dict: dict[str, Any],
        exp_number: int,
        train: AutoencoderDataset,
        val: AutoencoderDataset,
        results_folder: Path,
        random_state: int,
    ) -> dict[str, Any]:
        set_seed(random_state)

        exp_folder = results_folder / f"exp_{exp_number}"
        exp_folder.mkdir(exist_ok=True, parents=True)

        with open(exp_folder / "config.json", "w") as f:
            json.dump(cfg_dict, f, indent=4)

        config = ContextualBanditWithAutoencoderConfig(**cfg_dict)
        model = cls(config=config)

        model.fit(train, val)
        metrics = model.predict(val)

        score = calculate_auc(metrics)
        _, recalls, precisions = calculate_recall_precision_at_quantiles(metrics)

        results_summary = {
            "experiment_number": exp_number,
            "score": float(score),
            "recalls": [float(r) for r in recalls] if recalls else [],
            "precisions": [float(p) for p in precisions] if precisions else [],
            "config": cfg_dict,
            "n_metrics": len(metrics),
        }

        with open(exp_folder / "results_summary.json", "w") as f:
            json.dump(results_summary, f, indent=4)

        return results_summary

    @classmethod
    def _save_grid_search_results(
        cls,
        results: list[dict[str, Any]],
        results_folder: Path,
        test_folder: Path,
        elapsed_time: float,
    ) -> None:

        results_data = []
        for result in results:
            row = {
                "experiment": result["experiment_number"],
                "score": result["score"],
                **result["config"],
            }

            for i, recall in enumerate(result["recalls"]):
                row[f"recall_{i}"] = recall

            for i, precision in enumerate(result["precisions"]):
                row[f"precision_{i}"] = precision

            row["n_metrics"] = result.get("n_metrics", 0)
            results_data.append(row)

        results_df = pd.DataFrame(results_data)
        results_df.to_csv(results_folder / "all_results.csv", index=False)

        top_k = min(10, len(results))
        top_results = sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]

        summary = {
            "total_experiments": len(results),
            "elapsed_time_seconds": elapsed_time,
            "best_score": top_results[0]["score"] if top_results else 0.0,
            "best_config": top_results[0]["config"] if top_results else {},
            "top_results": top_results,
        }

        with open(results_folder / "grid_search_summary.json", "w") as f:
            json.dump(summary, f, indent=4)

        with open(test_folder / "config.json", "w") as f:
            json.dump(top_results[0]["config"], f, indent=4)
