# Gomoku AlphaZero

A self-contained AlphaZero-style engine for 15×15 freestyle gomoku, built so that
you can **play any checkpoint** at any point in training and feel the difference.

The training loop, checkpoint player, and dashboard are implemented. Training outputs stay under `runs/` and are excluded from Git.

```
python -m gomoku.train --config configs/default.yaml     # later, when you want to train
python -m gomoku.play  --latest                          # play the newest checkpoint
python -m gomoku.play  --list                            # see the strength ladder
```

---

## 1. Setup

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
```

Python 3.13 is deliberate: torch has no 3.14 wheels yet.

## 2. Prove the framework works before training anything

```bash
.venv/bin/python tests/test_all.py                    # 15 tests, ~5 s
.venv/bin/python -m gomoku.train --config configs/smoke.yaml   # 2 iterations, ~10 s
.venv/bin/python -m gomoku.play --config configs/smoke.yaml
```

The smoke run writes `runs/smoke/ckpt/init` (random weights) and
`gen_0000`/`gen_0001` (trained for a few steps). Playing them is the cheapest
possible check that the whole loop is wired correctly.

## 3. Playing against checkpoints

This is the part built for your goal.

```bash
python -m gomoku.play --list          # runs × generation × games × winrate
python -m gomoku.play --latest        # newest generation
python -m gomoku.play --checkpoint runs/main/ckpt/gen_0040 --sims 800
```

In the browser you get:

- **Human vs agent** or **Agent vs agent** mode;
- a checkpoint dropdown: every generation under `runs/*/ckpt/*`, each
  labelled with its games played, parameter count and win rate against the
  greedy baseline;
- in Agent vs agent mode, independent Black and White selectors. Pick any two
  checkpoints, or select **Greedy** for either side. The match autoplay can be
  paused and resumed;
- **Greedy** is also available as the human player's opponent;
- a **simulation slider** (50 to 2000): the same weights get stronger with more
  search, so you can separate "the network learned" from "the search is
  deeper";
- **visit heatmap** and top-5 move markers from the agent's actual search;
- undo, colour choice, move list, and the agent's own value estimate.

Agent-vs-agent example: gen 0069 played Black against gen 0059 as White at 50
simulations per move. Gen 0069 won on move 13.

![Self-play match: gen 0069 vs gen 0059](docs/screenshots/self-play-gen-0069-vs-gen-0059.png)

Checkpoints are self-describing (`model.pt` + `meta.json` holding the net
config), so switching generations never needs a matching config file.

A natural ladder to play: `init` (random) → `gen_0000` → `gen_0010` →
`gen_0050` → `gen_0100`. You should feel the jump from "places stones at
random" to "blocks your four" long before it plays well positionally.

## 4. Dashboard

```bash
.venv/bin/python -m gomoku.dashboard          # http://127.0.0.1:8770
```

Reads `runs/<name>/metrics.jsonl` every 3 seconds. It shows loss (total, policy,
value), win rate vs greedy, self-play throughput, and **policy entropy**, which
is the early-warning signal for the over-commitment that made an early
checkpoint play worse than the random one. Everything is on disk, so after a
crash, sleep, or reboot, the full history remains on disk. The header reports
"no update for N min" when training is not running.

The checkpoint table shows games in that pass, accumulated games, policy and
value loss, and evaluation score. Sort any column and page through the full
checkpoint history. The loss graph has independent Total / Policy / Value
toggles; its vertical scale follows the visible series, rather than forcing the
axis to start at zero.

![Training dashboard after iteration 69](docs/screenshots/training-dashboard.png)

One JSON row per iteration lands in `runs/<name>/metrics.jsonl`:

```json
{"t": 1797156049.9, "it": 1, "games": 8, "buffer": 379, "loss": 6.03,
 "policy": 5.46, "value": 0.57, "games_per_hour": 7765, "winrate_greedy": 0.0,
 "avg_plies": 64.0, "policy_entropy": 5.39, "value_absmean": 0.17}
```

Ctrl-C during training now writes `ckpt/gen_XXXX_interrupted` before exiting,
so a shutdown never loses the last iteration.

## 5. Training

### How the learning loop works

The network learns from games it plays against copies of itself. Each iteration has four steps:

1. **Search and play.** For each position, Monte Carlo tree search (MCTS) tests candidate moves. The network supplies move priors and a position value; the search combines those estimates with results from simulated branches. Root noise and move sampling add exploration early in a game.
2. **Turn games into examples.** Every position records the board, the MCTS visit distribution over the 225 moves, and the final outcome from the mover's point of view. A win is `+1`, a loss is `-1`, and a draw is `0`. The visit distribution is the policy target; the game result is the value target.
3. **Fit the network.** Examples go into a fixed-size replay buffer. The trainer samples batches, applies board symmetries, and updates the network with policy cross-entropy plus value mean-squared error. The buffer keeps recent experience available without storing every game forever.
4. **Measure and save.** The trainer evaluates against a greedy one-ply baseline when configured, appends metrics, and saves a checkpoint on the configured schedule. A checkpoint contains the model weights and network configuration. `--resume` loads the latest checkpoint and replay buffer, then continues with a fresh optimizer.

In shorthand:

```text
network -> MCTS -> self-play games -> replay buffer -> gradient updates
   ^                                                     |
   +---------- next iteration / checkpoint --------------+
```

The policy head answers, "Which moves did search prefer here?" The value head answers, "How likely is the current mover to win from here?" The targets come from the search and completed games, so this is bootstrapped self-play rather than learning from a supplied database of expert moves.

`configs/fast.yaml` is a practical example: 300 MCTS simulations per move, up to 400 self-play games per iteration, 400 optimizer steps, a 200,000-position replay buffer, evaluation after every iteration, and a checkpoint after every iteration. `minutes_per_iter: 5` makes the game count adapt to measured speed, subject to that 400-game cap. Use a smaller config for a smoke test; `configs/default.yaml` uses 400 simulations and a larger buffer.

Loss and win rate measure different things. Falling policy/value loss means the network fits its current replay targets better. `winrate_greedy` is the score in colour-swapped matches against the baseline; it is noisy at 40 games, so judge a trend across several checkpoints. It does not measure strength against a modern Gomoku engine.

To continue a run for five more iterations after iteration 64, for example:

```bash
.venv/bin/python -m gomoku.train --config configs/fast.yaml --resume --iterations 70
```

`iterations` is the ending iteration count, not the number of additional iterations. Starting at 65 and ending before 70 runs iterations 65 through 69.

### Publishing checkpoints

Training outputs stay in `runs/`; `.gitignore` excludes checkpoints, metrics, and replay buffers from ordinary commits. The selected checkpoints from the `fast` run are published under `models/fast/`. Each directory contains `model.pt` (about 3.1 MB) and `meta.json`; the seven models total about 22 MB. The run configuration is `configs/fast.yaml`.

| Checkpoint | Games played | Score vs greedy |
|---|---:|---:|
| [gen_0009](models/fast/gen_0009/) | 1,530 | 2.5% |
| [gen_0019](models/fast/gen_0019/) | 3,516 | 40% |
| [gen_0029](models/fast/gen_0029/) | 5,518 | 47.5% |
| [gen_0039](models/fast/gen_0039/) | 7,520 | 77.5% |
| [gen_0049](models/fast/gen_0049/) | 9,522 | 65% |
| [gen_0059](models/fast/gen_0059/) | 11,524 | 52.5% |
| [gen_0069](models/fast/gen_0069/) | 14,373 | 60% |

The scores use 40 colour-swapped games per checkpoint and vary substantially, so treat them as noisy samples. To load one of these committed models, pass its directory to the player, for example:

```bash
.venv/bin/python -m gomoku.play --checkpoint models/fast/gen_0069 --sims 400
```

Avoid committing every generation: Git retains old versions, so deleting checkpoints later does not recover the repository space.

GitHub warns on regular Git files above 50 MiB and rejects individual files above 100 MiB. Git LFS can store larger files outside the Git object history; its per-file limit depends on the GitHub plan (2 GB on Free and Pro, 4 GB on Team, 5 GB on Enterprise Cloud), and storage/bandwidth quotas may apply. For a growing checkpoint ladder, publish selected files as GitHub Release assets or use a model-hosting service, then keep links and metadata in this repository. There is no practical benefit to putting replay buffers in Git; they are much larger and are only needed to resume training.

```bash
.venv/bin/python -m gomoku.train --config configs/fast.yaml      # ~5 min per pass
.venv/bin/python -m gomoku.train --config configs/quick.yaml     # 2 iterations
.venv/bin/python -m gomoku.train --config configs/default.yaml   # the long run
.venv/bin/python -m gomoku.train --config configs/default.yaml --resume
```

### Iterations that fit a time budget

`run.minutes_per_iter` turns a pass into a wall-clock target instead of a fixed
game count. The driver measures seconds-per-game, then trims `games_per_iter`
so the next pass lands near the budget. It is self-correcting, so it works on a
laptop, a rented GPU, or with a different `sims` setting:

```yaml
run:
  minutes_per_iter: 5      # 0 = off (use games_per_iter exactly)
  games_per_iter: 400      # upper bound, not a target
  checkpoint_every: 1      # one playable checkpoint per 5-minute pass
```

The first pass uses an estimate keyed to `selfplay.sims`, so it comes in a
little short; from the second pass on, the target is respected. `configs/fast.yaml`
is exactly this: 5-minute passes, a checkpoint each time, 20 passes in ~100 minutes.

Each iteration: *N* self-play games → replay buffer → *K* optimiser steps →
optional eval → checkpoint. Every `run.checkpoint_every` iterations (default
**5**) a full checkpoint directory is written, and the last iteration always
writes one. Each is ~3 MB, so 100 iterations costs ~60 MB.

Checkpoints land in `runs/<name>/ckpt/gen_XXXX/`. `latest.json` points at the
newest, and `--resume` continues from it, buffer included.

Config knobs that matter:

| Knob | Default | Effect |
|---|---|---|
| `selfplay.sims` | 400 | Search per move. The main strength/throughput dial. |
| `run.games_per_iter` | 200 | Games per iteration (upper bound when a time budget is set). |
| `run.minutes_per_iter` | 0 | Target wall-clock per pass; trims the game count. |
| `run.checkpoint_every` | 5 | One checkpoint directory every N iterations (plus the last). |
| `train.steps_per_iter` | 400 | Optimiser steps per iteration (fixed budget, not a full pass). |
| `net.channels` | 96 | Width. 64 is cheap, 128 is the sensible ceiling here. |
| `net.blocks` | 4 | Depth. Dilations `[1,2,4]` give a full-board receptive field. |
| `mcts.dirichlet_eps` | 0.25 | Root exploration noise. |
| `selfplay.temperature_moves` | 12 | Opening randomness. |

## 6. Measured on this machine

M4 Pro, 20-core GPU, 24 GB. Net: 4 blocks × 96 channels, 0.80 M parameters.

| Quantity | Measured |
|---|---|
| MCTS throughput (400 sims, batch 32) | **6,250 sims/s** |
| One self-play game (400 sims/move) | **~2 s** |
| Self-play rate (full loop) | **~1,350 to 1,600 games/h** |
| Training | ~2,000 positions/s → 1M positions ≈ 8 min |
| Checkpoint size | ~3 MB (0.8 M params fp32) |

So 30k self-play games is roughly **19 to 22 hours**, and training is a small
fraction of that. Self-play dominates, as expected.

## 7. What is implemented

**Engine** (`gomoku/game.py`)
- Bitboard board, O(1) win check via precomputed 5-windows, overline wins.
- Perspective-normalised 4-plane inputs, 8 dihedral symmetries.
- `immediate_wins()` finds every winning move in one pass over the windows.

**Search** (`gomoku/mcts.py`)
- PUCT with virtual-loss batching, Dirichlet root noise, temperature sampling.
- **Lazy child creation**: nodes are materialised on first selection, which cut
  search cost by 2× versus eager expansion (89 k node creations per 400 sims
  down to ~400).
- **MCTS-solver**: proved wins/losses/draws propagate and are never searched
  again; a forced win at the root is returned without spending a simulation.

**Network** (`gomoku/network.py`)
- Dilated residual trunk, policy head over all 225 cells, value head, optional
  auxiliary head. Saves a self-describing checkpoint.

**Training** (`gomoku/train.py`)
- Ring replay buffer (fp16 policies, uint8 boards), symmetry augmentation,
  AdamW, gradient clipping, periodic eval against greedy, resumable.

**Evaluation** (`gomoku/evaluate.py`)
- Matches between any two checkpoints or baselines, colour-swapped, Elo estimate.

## 8. Deliberately left as next steps

These are the upgrades that pay, in this order:

1. **Threat-space search at the root** (VCF). A few hundred lines and it removes
   the classic blunder class that pure MCTS still makes at 400 sims.
2. **Gumbel AlphaZero targets** (`gumbel_scale`, top-k sampling, completed-Q
   policy targets). Designed for 32 to 64 simulations; big win if you want to train
   on a battery budget.
3. **Tree reuse** between moves of one game (currently every move rebuilds).
4. **Playout-cap randomisation** (KataGo): full search on some moves, 64 sims on
   most, ~3× more games per hour.
5. **Multi-process self-play** (`selfplay.workers > 1` is wired but unproven on
   MPS; each process gets its own Metal context).
6. **Auxiliary heads** (`net.aux: true`): the loss path is implemented and off
   by default; turn it on once you have a baseline.

## 9. Reading the strength ladder

`winrate_greedy` is a score in [0, 1] against the greedy 1-ply baseline, over
`run.eval_games` colour-swapped games. Two things to keep in mind:

- **Noise.** 40 games gives roughly ±7 points; 100 games ±5. Treat small moves
  as flat.
- **Early runs get worse before they get better.** 400 games is a fraction of a
  percent of what AlphaZero needs. Early on the policy head over-commits to the
  openings it has seen, which can make it play *more predictably* than the
  random checkpoint even while its value head improves. The scheduler now caps
  optimiser steps at one pass over the buffer, which removes most of that.
  Judge progress at 2,000+ games, not 200.

`random init` is the honest zero point. Compare each generation against it with:

```bash
python -m gomoku.evaluate --a runs/main/ckpt/gen_0010 --b runs/main/ckpt/init --games 100
```

## 10. One design caveat

Freestyle 15×15 gomoku is a **proven win for Black** (Allis et al., 1993), so a
value head trained only on self-play will drift toward "Black wins". That does
not stop the bot from being a good opponent, but it does mean:

- evaluate with **colour-swapped pairs** (already the default in `arena.py`);
- do not read a near-100 % Black win rate as a bug;
- if you later want a balanced game, add Swap2 openings or Renju forbidden
   moves; the engine has one place (`GameState.play`) to enforce them.

## 11. Layout

```
gomoku/
  game.py        rules, bitboards, planes, symmetries
  network.py     dilated residual net, checkpoint save/load
  mcts.py        PUCT + solver + lazy expansion
  selfplay.py    one game of self-play
  replay.py      ring buffer, batch reconstruction
  train.py       training loop
  arena.py       matches
  opponents.py   random, greedy, net wrapper
  play.py        local web UI server
  dashboard.py   metrics dashboard
  metrics.py     JSONL metric log
  evaluate.py    checkpoint-vs-checkpoint CLI
web/index.html      the board UI
web/dashboard.html  the training dashboard
configs/         default.yaml, quick.yaml, smoke.yaml
tests/test_all.py
```
