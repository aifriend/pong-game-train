"""
Evaluation Suite for Pong AI Agent.

Evaluates trained PPO agents against multiple opponent types and reports
performance metrics to validate master-level achievement.

Master-Level Benchmarks:
- slow_ai: >= 90% win rate
- beginner_ai: >= 75% win rate
- medium_ai: >= 65% win rate
- normal_ai: >= 55% win rate
- reactive_ai: >= 50% win rate
- master_ai: >= 60% win rate
- expert_ai: >= 80% of games avoid a completed defeat

Usage:
    python scripts/evaluate_agent.py --weights models_v7/confidence_ensemble.json --episodes 20
"""

import argparse
import time
import numpy as np
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from pong.env.pong_headless import (
    SUPPORTED_OBS_FEATURES,
    OpponentType,
    PongHeadlessEnv,
)
from pong.ensemble import load_player
from pong.evaluation import (
    EpisodeMetrics,
    SEED_SETS,
    evaluate_head_to_head,
    evaluation_seed,
)

# Master-level benchmarks
BENCHMARKS = {
    OpponentType.SLOW_AI: 0.90,  # Should easily beat
    OpponentType.BEGINNER_AI: 0.75,  # Phase 1 validation
    OpponentType.MEDIUM_AI: 0.65,  # Between beginner and normal
    OpponentType.NORMAL_AI: 0.55,  # Phase 2 validation
    OpponentType.REACTIVE_AI: 0.50,  # Phase 3 validation
    OpponentType.MASTER_AI: 0.60,  # Beatable predictive master
}

DEFENSIVE_BENCHMARKS = {OpponentType.EXPERT_AI: 0.80}


def benchmark_status(opponent_type: OpponentType, result: Dict[str, Any]):
    if opponent_type in DEFENSIVE_BENCHMARKS:
        return (
            1.0 - result["losses"] / result["n_episodes"],
            DEFENSIVE_BENCHMARKS[opponent_type],
            "survival",
        )
    return result["win_rate"], BENCHMARKS[opponent_type], "win rate"


def load_model(weights_path: str):
    """
    Load a Stable-Baselines3 checkpoint or confidence-ensemble manifest.

    Args:
        weights_path: Path to a PPO .zip or ensemble .json file

    Returns:
        Loaded player with a PPO-compatible predict interface
    """
    path = Path(weights_path)

    if path.suffix not in (".zip", ".json"):
        path = Path(str(path) + ".zip")

    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    model = load_player(str(path))
    print(f"✅ Loaded player from {path}")
    return model


def evaluate_against_opponent(
    model,
    opponent_type: OpponentType,
    n_episodes: int = 20,
    ball_speed: float = 1.0,
    max_steps: int = 5000,
    verbose: bool = True,
    obs_features: Optional[List[str]] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluate model against a specific opponent type.

    Args:
        model: Trained SB3 model
        opponent_type: Type of opponent to play against
        n_episodes: Number of evaluation episodes
        ball_speed: Ball speed multiplier
        max_steps: Maximum simulation steps per episode
        verbose: Print progress
        obs_features: Additional observation features used during training
        seed: Optional first seed for reproducible launch sequences

    Returns:
        Dictionary with evaluation results
    """
    env = PongHeadlessEnv(
        ball_speed_multiplier=ball_speed,
        opponent_type=opponent_type,
        agent_controlled_opponent=False,
        max_steps=max_steps,
        obs_features=obs_features,
    )

    if model.observation_space.shape[0] != env.observation_space.shape[0]:
        raise ValueError(
            f"Model expects a {model.observation_space.shape[0]}-dim observation "
            f"but this environment provides {env.observation_space.shape[0]} dims. "
            "Pass --obs-features with the same features used during training."
        )

    wins = 0
    losses = 0
    draws = 0
    completed = 0
    leading = 0
    trailing = 0
    total_score_diff = 0
    total_rallies = 0
    rally_counts = []
    metrics = EpisodeMetrics()

    for ep in range(n_episodes):
        obs, info = env.reset(seed=None if seed is None else seed + ep)
        metrics.start_episode(info)
        done = False
        terminated = False

        while not done:
            started = time.perf_counter_ns()
            action, _ = model.predict(obs, deterministic=True)
            latency_ms = (time.perf_counter_ns() - started) / 1_000_000
            obs, reward, terminated, truncated, info = env.step(action)
            metrics.record_step(info, latency_ms)
            done = terminated or truncated

        # Track results
        player_score = info.get("player_score", 0)
        opponent_score = info.get("opponent_score", 0)

        if terminated:
            completed += 1
            if player_score > opponent_score:
                wins += 1
            else:
                losses += 1
        elif player_score > opponent_score:
            leading += 1
        elif opponent_score > player_score:
            trailing += 1
        else:
            draws += 1

        total_score_diff += player_score - opponent_score
        avg_rally = info.get("avg_rally", 0)
        total_rallies += avg_rally
        rally_counts.append(avg_rally)

        if verbose:
            if not terminated and player_score > opponent_score:
                result = "LEAD"
            elif not terminated and opponent_score > player_score:
                result = "BEHIND"
            elif player_score > opponent_score:
                result = "WIN"
            elif opponent_score > player_score:
                result = "LOSS"
            else:
                result = "DRAW"
            tag = "" if terminated else "  [unfinished]"
            print(
                f"  Episode {ep+1}/{n_episodes}: {result} ({player_score}-{opponent_score}){tag}"
            )

    env.close()

    win_rate = wins / n_episodes
    avg_score_diff = total_score_diff / n_episodes
    avg_rally = total_rallies / n_episodes
    rally_std = np.std(rally_counts) if rally_counts else 0

    return {
        **metrics.summary(),
        "opponent": opponent_type.value,
        "n_episodes": n_episodes,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "unfinished": n_episodes - completed,
        "leading": leading,
        "trailing": trailing,
        "win_rate": win_rate,
        "decided_win_rate": (wins / completed) if completed else None,
        "unfinished_rate": (n_episodes - completed) / n_episodes,
        "avg_score_diff": avg_score_diff,
        "avg_rally": avg_rally,
        "rally_std": rally_std,
    }


def run_full_evaluation(
    model,
    n_episodes: int = 20,
    max_steps: int = 5000,
    verbose: bool = True,
    obs_features: Optional[List[str]] = None,
    seed: Optional[int] = None,
) -> Tuple[Dict[str, Dict[str, Any]], bool]:
    """
    Run full evaluation against all opponent types.

    Args:
        model: Trained SB3 model
        n_episodes: Episodes per opponent
        max_steps: Maximum simulation steps per episode
        verbose: Print progress
        obs_features: Additional observation features used during training
        seed: Optional first seed for reproducible launch sequences

    Returns:
        Tuple of (results_dict, passed_all_benchmarks)
    """
    results = {}
    all_passed = True

    opponents = [
        (OpponentType.SLOW_AI, "Slow AI", 0.6),
        (OpponentType.BEGINNER_AI, "Beginner AI", 0.7),
        (OpponentType.MEDIUM_AI, "Medium AI", 0.8),
        (OpponentType.NORMAL_AI, "Normal AI", 0.9),
        (OpponentType.REACTIVE_AI, "Reactive AI", 1.0),
        (OpponentType.MASTER_AI, "Master AI", 1.0),
        (OpponentType.EXPERT_AI, "Expert AI", 1.0),
    ]

    print("\n" + "=" * 60)
    print("🎯 PONG AI EVALUATION SUITE")
    print("=" * 60)

    for opponent_type, name, ball_speed in opponents:
        print(f"\n📊 Evaluating vs {name}...")

        result = evaluate_against_opponent(
            model,
            opponent_type,
            n_episodes,
            ball_speed=ball_speed,
            max_steps=max_steps,
            verbose=verbose,
            obs_features=obs_features,
            seed=seed,
        )
        results[opponent_type.value] = result

        metric, benchmark, metric_name = benchmark_status(opponent_type, result)
        passed = metric >= benchmark

        if not passed:
            all_passed = False

        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"\n  Results vs {name}:")
        print(
            f"    {metric_name.title()}: {metric*100:.1f}% "
            f"(benchmark: {benchmark*100:.0f}%) {status}"
        )
        print(
            f"    Record: {result['wins']}W-{result['losses']}L-{result['draws']}D, {result['unfinished']} unfinished"
        )
        print(f"    Avg Score Diff: {result['avg_score_diff']:+.1f}")
        print(f"    Avg Rally: {result['avg_rally']:.1f} (σ={result['rally_std']:.2f})")
        first_contact = result["first_contact_rate"]
        recovery = result["recovery_rate"]
        if first_contact is not None:
            print(f"    First Contact: {first_contact*100:.1f}%")
        if recovery is not None:
            print(f"    Next-point Recovery: {recovery*100:.1f}%")
        if result["p95_action_ms"] is not None:
            print(f"    p95 Action Latency: {result['p95_action_ms']:.2f} ms")

    # Print summary
    print("\n" + "=" * 60)
    print("📋 EVALUATION SUMMARY")
    print("=" * 60)

    for opponent_type, name, ball_speed in opponents:
        result = results[opponent_type.value]
        metric, benchmark, metric_name = benchmark_status(opponent_type, result)
        passed = metric >= benchmark
        status = "✅" if passed else "❌"
        print(
            f"  {status} {name}: {metric*100:.1f}% {metric_name} "
            f"(need {benchmark*100:.0f}%)"
        )

    print("\n" + "-" * 60)
    if all_passed:
        print("🏆 MASTER LEVEL ACHIEVED! All benchmarks passed!")
    else:
        print("⚠️  Some benchmarks not met. Continue training.")
    print("-" * 60)

    return results, all_passed


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Pong AI agent (Stable-Baselines3 models)"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="models_v7/confidence_ensemble.json",
        help="Path to a PPO .zip or ensemble .json player",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of episodes per opponent",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5000,
        help="Maximum simulation steps per episode (default: 5000)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-episode output",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default=None,
        choices=[
            "slow_ai",
            "beginner_ai",
            "medium_ai",
            "normal_ai",
            "reactive_ai",
            "master_ai",
            "expert_ai",
        ],
        help="Evaluate against specific opponent only",
    )
    parser.add_argument(
        "--obs-features",
        nargs="+",
        choices=SUPPORTED_OBS_FEATURES,
        default=[],
        help="Observation features used to train the model",
    )
    parser.add_argument(
        "--head-to-head",
        type=str,
        default=None,
        help="Baseline PPO .zip or ensemble .json for a side-swapped match",
    )
    parser.add_argument(
        "--seed-set",
        choices=list(SEED_SETS),
        default="validation",
        help="Named evaluation seed split (ignored when --seed is provided)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Explicit first seed, overriding --seed-set",
    )
    args = parser.parse_args()

    # Load model
    print(f"Loading model from {args.weights}...")

    try:
        model = load_model(args.weights)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return 1
    except ValueError as e:
        print(f"❌ {e}")
        return 1
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return 1

    obs_features = args.obs_features or getattr(model, "obs_features", [])
    seed = evaluation_seed(args.seed_set, 0, args.seed)

    if args.head_to_head:
        baseline = load_model(args.head_to_head)
        result = evaluate_head_to_head(
            model,
            baseline,
            n_episodes=args.episodes,
            seed=seed,
            obs_features=obs_features,
            max_steps=args.max_steps,
        )
        print(
            f"Head-to-head: {result['wins']}W-{result['losses']}L-"
            f"{result['draws']}D, {result['unfinished']} unfinished"
        )
        print(f"  Completed win rate: {result['win_rate']*100:.1f}%")
        print(f"  Avg score diff: {result['avg_score_diff']:+.2f}")
        print(f"  Candidate p95 latency: {result['candidate_p95_action_ms']:.2f} ms")
        return 0 if result["win_rate"] >= 0.60 else 1

    # Single opponent evaluation
    if args.opponent:
        opponent_mapping = {
            "slow_ai": OpponentType.SLOW_AI,
            "beginner_ai": OpponentType.BEGINNER_AI,
            "medium_ai": OpponentType.MEDIUM_AI,
            "normal_ai": OpponentType.NORMAL_AI,
            "reactive_ai": OpponentType.REACTIVE_AI,
            "master_ai": OpponentType.MASTER_AI,
            "expert_ai": OpponentType.EXPERT_AI,
        }
        opponent_type = opponent_mapping[args.opponent]

        print(f"\n📊 Evaluating vs {args.opponent}...")
        result = evaluate_against_opponent(
            model,
            opponent_type,
            n_episodes=args.episodes,
            max_steps=args.max_steps,
            verbose=not args.quiet,
            obs_features=obs_features,
            seed=seed,
        )

        metric, benchmark, metric_name = benchmark_status(opponent_type, result)
        passed = metric >= benchmark
        status = "✅ PASS" if passed else "❌ FAIL"

        print(
            f"\n  {metric_name.title()}: {metric*100:.1f}% "
            f"(benchmark: {benchmark*100:.0f}%) {status}"
        )
        print(
            f"  Record: {result['wins']}W-{result['losses']}L-{result['draws']}D, {result['unfinished']} unfinished"
        )

        return 0 if passed else 1

    # Full evaluation
    results, passed = run_full_evaluation(
        model,
        n_episodes=args.episodes,
        max_steps=args.max_steps,
        verbose=not args.quiet,
        obs_features=obs_features,
        seed=args.seed,
    )

    # Return exit code based on benchmark results
    return 0 if passed else 1


if __name__ == "__main__":
    exit(main() or 0)
