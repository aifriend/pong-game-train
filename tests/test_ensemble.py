"""Tests for confidence-ensemble player loading and action selection."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from pong.ensemble import ConfidenceEnsemble, load_player
from pong.env.pong_headless import PongHeadlessEnv

FEATURES = [
    "paddle_velocity",
    "opponent_velocity",
    "intercept_y",
    "time_to_intercept",
]


def make_model(probabilities=None):
    env = PongHeadlessEnv(obs_features=FEATURES)
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=4,
        batch_size=4,
        policy_kwargs={"net_arch": [16]},
        device="cpu",
        verbose=0,
    )
    model.obs_features = FEATURES.copy()
    if probabilities is not None:
        distribution = SimpleNamespace(
            distribution=SimpleNamespace(
                probs=torch.tensor([probabilities], dtype=torch.float32)
            )
        )
        model.policy.get_distribution = lambda tensor: distribution
    env.close()
    return model


def test_confidence_ensemble_selects_highest_confidence_action():
    ensemble = ConfidenceEnsemble(
        [
            make_model([0.2, 0.5, 0.3]),
            make_model([0.1, 0.2, 0.7]),
            make_model([0.8, 0.1, 0.1]),
        ]
    )
    action, _ = ensemble.predict(np.zeros(13, dtype=np.float32), deterministic=True)
    assert action == 0
    assert ensemble.observation_space.shape == (13,)
    assert ensemble.obs_features == FEATURES


def test_ensemble_manifest_round_trip(tmp_path):
    first = make_model()
    second = make_model()
    first.save(tmp_path / "first.zip")
    second.save(tmp_path / "second.zip")
    manifest = tmp_path / "player.json"
    manifest.write_text(
        json.dumps(
            {
                "type": "confidence_ensemble_v1",
                "models": [{"path": "first.zip"}, {"path": "second.zip"}],
            }
        )
    )
    player = load_player(str(manifest), device="cpu")
    assert isinstance(player, ConfidenceEnsemble)
    assert len(player.models) == 2
    assert player.observation_space.shape == (13,)


def test_ensemble_rejects_mismatched_observations():
    first = make_model()
    second = make_model()
    second.observation_space = SimpleNamespace(shape=(9,))
    with pytest.raises(ValueError, match="observation shape"):
        ConfidenceEnsemble([first, second])
