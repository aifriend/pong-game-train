"""Confidence-based ensemble playback for complementary Pong policies."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO


class ConfidenceEnsemble:
    """Select the action with the highest confidence across member policies."""

    def __init__(self, models: list[PPO]):
        if not models:
            raise ValueError("ConfidenceEnsemble requires at least one model")
        observation_shape = models[0].observation_space.shape
        action_count = models[0].action_space.n
        if any(model.observation_space.shape != observation_shape for model in models):
            raise ValueError("Ensemble members must share one observation shape")
        if any(model.action_space.n != action_count for model in models):
            raise ValueError("Ensemble members must share one action space")
        self.models = models
        self.observation_space = models[0].observation_space
        self.action_space = models[0].action_space
        self.obs_features = list(getattr(models[0], "obs_features", []))
        self.physics_version = getattr(models[0], "physics_version", None)
        self.training_method = "confidence_ensemble_v1"

    def _action_probabilities(self, observation: np.ndarray) -> list[np.ndarray]:
        probabilities = []
        with torch.no_grad():
            for model in self.models:
                tensor = torch.as_tensor(
                    observation, dtype=torch.float32, device=model.device
                ).reshape(1, -1)
                distribution = model.policy.get_distribution(tensor)
                probabilities.append(distribution.distribution.probs[0].cpu().numpy())
        return probabilities

    def predict(self, observation: np.ndarray, deterministic: bool = True):
        probabilities = self._action_probabilities(observation)
        confidences = [float(probs.max()) for probs in probabilities]
        if deterministic:
            model_index = int(np.argmax(confidences))
            return int(np.argmax(probabilities[model_index])), None

        weights = np.asarray(confidences, dtype=np.float64)
        weights /= weights.sum()
        model_index = int(np.random.choice(len(self.models), p=weights))
        return self.models[model_index].predict(observation, deterministic=False)


def load_player(weights_path: str, device: str = "auto") -> Any:
    """Load a single PPO checkpoint or a confidence-ensemble manifest."""
    path = Path(weights_path)
    if not path.exists() and path.suffix != ".json":
        zipped = path.with_suffix(".zip")
        if zipped.exists():
            path = zipped
    if path.suffix == ".json":
        manifest = json.loads(path.read_text())
        if manifest.get("type") != "confidence_ensemble_v1":
            raise ValueError(f"Unsupported player manifest: {path}")
        models = [
            PPO.load(str(path.parent / entry["path"]), device=device)
            for entry in manifest["models"]
        ]
        return ConfidenceEnsemble(models)
    return PPO.load(str(path), device=device)
