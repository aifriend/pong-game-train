# CLI Commands

Available commands when using `uv run`:

| Command | Description |
|---------|-------------|
| `uv run pong` | Play against the expert predictive AI |
| `uv run pong --difficulty normal` | Play against an easier opponent |
| `uv run pong-play` | Play the game (same options as `pong`) |
| `uv run pong-train` | Train PPO agent (full curriculum) |
| `uv run pong-eval` | Evaluate trained agent |
| `uv run main.py` | Play the game (entry point) |
| `uv run -m pong` | Play the game (module) |

Difficulty choices are `slow`, `beginner`, `medium`, `normal`, `reactive`, and `expert`. Evaluation uses each opponent’s curriculum ball speed and a 5,000-step cap; override it with `pong-eval --max-steps N`.

Use **UP/DOWN** or **W/S** to move, **Shift+S** for a faster reset, and **ESC** to quit.

To compare a saved PPO model with the scripted expert:

```bash
uv run python scripts/play_against_model.py --weights models_v7/confidence_ensemble.json
uv run python scripts/play_against_model.py --opponent expert
uv run python scripts/play_against_model.py --opponent planner
```

New checkpoints store their observation features and configure playback automatically. For a checkpoint without that metadata, pass its features explicitly:

```bash
uv run python scripts/play_against_model.py --weights models_v7/confidence_ensemble.json \
  --obs-features paddle_velocity opponent_velocity intercept_y time_to_intercept
uv run python scripts/evaluate_agent.py --weights models_v7/confidence_ensemble.json \
  --obs-features paddle_velocity opponent_velocity intercept_y time_to_intercept
```

Evaluation provides named seed splits and side-swapped matches:

```bash
uv run python scripts/evaluate_agent.py --seed-set validation --episodes 50
uv run python scripts/evaluate_agent.py --seed-set final_test --episodes 200
uv run python scripts/evaluate_agent.py --episodes 100 \
  --head-to-head models_v7/confidence_ensemble.json
```
