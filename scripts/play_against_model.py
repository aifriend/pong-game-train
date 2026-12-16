"""
Play Against Trained PPO Model.

Interactive pygame script: human (right paddle) vs PPO agent (left paddle).
Uses the same headless env physics the model was trained on.

Controls:
    UP / DOWN arrows  - Move paddle
    ESC / Close window - Quit

Usage:
    PYTHONPATH=. python scripts/play_against_model.py
    PYTHONPATH=. python scripts/play_against_model.py --speed 0.8
    PYTHONPATH=. python scripts/play_against_model.py --weights models_v6/ppo_final.zip
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pygame

from pong.ensemble import load_player
from pong.env.mirroring import build_mirrored_observation
from pong.env.pong_headless import (
    SUPPORTED_OBS_FEATURES,
    GameConfig,
    OpponentType,
    PongHeadlessEnv,
)


def build_mirrored_obs(env: PongHeadlessEnv) -> np.ndarray:
    """Build a mirrored observation for backward-compatible script imports."""
    return build_mirrored_observation(env)


def apply_model_action(env: PongHeadlessEnv, action: int):
    """Set the model action applied by the next environment step."""
    env.set_opponent_action(action)


def main():
    parser = argparse.ArgumentParser(description="Play Pong against PPO or expert AI")
    parser.add_argument(
        "--weights",
        type=str,
        default="models_v7/confidence_ensemble.json",
        help="Path to PPO model .zip file",
    )
    parser.add_argument(
        "--speed", type=float, default=1.0, help="Ball speed multiplier (default: 1.0)"
    )
    parser.add_argument(
        "--opponent",
        choices=["model", "expert", "planner"],
        default="model",
        help="Use the trained model or the wall-predictive expert",
    )
    parser.add_argument(
        "--obs-features",
        nargs="+",
        choices=SUPPORTED_OBS_FEATURES,
        default=[],
        help="Observation features used to train the model",
    )
    args = parser.parse_args()

    model = None
    if args.opponent == "model":
        weights = Path(args.weights)
        if not weights.exists() and not weights.with_suffix(".zip").exists():
            print(f"Model not found: {weights}")
            sys.exit(1)
        model = load_player(str(weights))
        print(f"Loaded model: {weights}")

    obs_features = args.obs_features or getattr(model, "obs_features", [])
    config = GameConfig(obs_features=tuple(obs_features))
    env = PongHeadlessEnv(
        render_mode="rgb_array",
        ball_speed_multiplier=args.speed,
        opponent_type=(
            OpponentType.EXPERT_AI if args.opponent == "expert" else OpponentType.AGENT
        ),
        agent_controlled_opponent=model is not None or args.opponent == "planner",
        config=config,
    )
    if (
        model is not None
        and model.observation_space.shape != env.observation_space.shape
    ):
        parser.error(
            f"Model expects {model.observation_space.shape} but playback provides "
            f"{env.observation_space.shape}; pass the model's training features "
            "with --obs-features."
        )

    pygame.init()
    screen = pygame.display.set_mode((config.screen_width, config.screen_height))
    pygame.display.set_caption(
        f"Pong — YOU (right) vs {args.opponent.upper()} AI (left)"
    )
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 48, bold=True)
    small_font = pygame.font.SysFont("monospace", 24)

    obs, _ = env.reset()
    running = True
    game_over = False
    game_over_timer = 0

    print("\n🏓 PONG — Use UP/DOWN arrows. ESC to quit.\n")

    while running:
        # --- Events ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        if not running:
            break

        # --- Handle game-over pause ---
        if game_over:
            pygame.time.wait(50)
            game_over_timer -= 50
            if game_over_timer <= 0:
                obs, _ = env.reset()
                game_over = False
            continue

        # --- Human input (right paddle) ---
        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP]:
            human_action = 1
        elif keys[pygame.K_DOWN]:
            human_action = 2
        else:
            human_action = 0

        if model is not None:
            mirrored_obs = build_mirrored_obs(env)
            model_action, _ = model.predict(mirrored_obs, deterministic=True)
            apply_model_action(env, int(model_action))
        elif args.opponent == "planner":
            apply_model_action(env, env.planned_action("opponent"))

        # --- Step environment ---
        obs, reward, terminated, truncated, info = env.step(human_action)

        # --- Render ---
        frame = env._render_frame()  # (H, W, 3) uint8
        surface = pygame.surfarray.make_surface(
            np.transpose(frame, (1, 0, 2))  # pygame wants (W, H, 3)
        )
        screen.blit(surface, (0, 0))

        # Score overlay
        score_text = font.render(
            f"{env.opponent_score}   {env.player_score}",
            True,
            (255, 255, 255),
        )
        screen.blit(
            score_text, (config.screen_width // 2 - score_text.get_width() // 2, 20)
        )

        # Labels
        ai_label = small_font.render("AI", True, (180, 180, 180))
        you_label = small_font.render("YOU", True, (180, 180, 180))
        screen.blit(
            ai_label, (config.screen_width // 4 - ai_label.get_width() // 2, 70)
        )
        screen.blit(
            you_label, (3 * config.screen_width // 4 - you_label.get_width() // 2, 70)
        )

        # Center dotted line
        for y in range(0, config.screen_height, 20):
            pygame.draw.rect(
                screen, (80, 80, 80), (config.screen_width // 2 - 1, y, 2, 10)
            )

        # --- Game over detection ---
        if terminated:
            if env.player_score > env.opponent_score:
                result = "YOU WIN!"
                color = (0, 255, 100)
            else:
                result = "AI WINS"
                color = (255, 80, 80)
            result_text = font.render(result, True, color)
            screen.blit(
                result_text,
                (
                    config.screen_width // 2 - result_text.get_width() // 2,
                    config.screen_height // 2 - result_text.get_height() // 2,
                ),
            )
            game_over = True
            game_over_timer = 2000  # 2 seconds pause

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    print("Thanks for playing!")


if __name__ == "__main__":
    main()
