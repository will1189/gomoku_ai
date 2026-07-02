"""Main training loop: self-play -> train network -> evaluate -> repeat.

Implements AlphaZero-style training with:
- MCTS self-play
- Cosine LR decay (persistent across resume)
- New vs old network gating every iteration
- Persistent optimizer momentum and replay buffer
- 8-fold board symmetry augmentation
"""

import os
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from board import Board
from config import (
    BOARD_SIZE,
    SELF_PLAY_GAMES,
    BATCH_SIZE,
    LEARNING_RATE,
    LR_MIN,
    WEIGHT_DECAY,
    EPOCHS_PER_ITER,
    POLICY_LOSS_WEIGHT,
    CHECKPOINT_DIR,
    BUFFER_CHECKPOINT,
    COSINE_DECAY,
    COSINE_T_MAX_ITERS,
    EVAL_GAMES,
    EVAL_SIMULATIONS,
    EVAL_WIN_THRESHOLD,
)
from mcts import MCTSPlayer
from network import ModelWrapper, get_device
from self_play import generate_self_play_data, build_training_buffer


def augment_example(state: np.ndarray, policy: np.ndarray, value: float) -> list:
    """Generate 8 symmetric variants of a single (state, policy, value) example.

    The 5 input planes and the policy vector are rotated/flipped together.
    The value and the color channel (plane 4) are invariant under spatial transforms.
    """
    variants = []
    board_size = BOARD_SIZE
    policy_board = policy.reshape(board_size, board_size)

    for k in range(4):  # rotations 0, 90, 180, 270
        rot_state = np.rot90(state, k=k, axes=(1, 2))
        rot_policy = np.rot90(policy_board, k=k)
        variants.append((rot_state, rot_policy.flatten(), value))

        flip_state = np.flip(rot_state, axis=2)
        flip_policy = np.flip(rot_policy, axis=1)
        variants.append((flip_state, flip_policy.flatten(), value))

    return variants


def cosine_lr(iteration: int, base_lr: float, min_lr: float, t_max: int) -> float:
    """Cosine annealing LR schedule."""
    t = min(iteration, t_max)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t / max(1, t_max)))


def make_optimizer(model: ModelWrapper) -> AdamW:
    return AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)


def train_on_buffer(
    model: ModelWrapper,
    optimizer: AdamW,
    buffer,
    batch_size: int,
    epochs: int,
    lr: float,
):
    if len(buffer) < batch_size:
        print(f"Buffer too small ({len(buffer)}), skipping training.")
        return None

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    model.net.train()

    device = model.device
    losses = []
    for epoch in range(epochs):
        indices = np.random.permutation(len(buffer))
        epoch_policy_loss = 0.0
        epoch_value_loss = 0.0
        batches = 0

        for start in range(0, len(buffer), batch_size):
            end = min(start + batch_size, len(buffer))
            batch_idx = indices[start:end]
            batch = [buffer[i] for i in batch_idx]

            states = torch.from_numpy(np.stack([e[0] for e in batch])).to(device)
            target_policies = torch.from_numpy(np.stack([e[1] for e in batch])).to(device)
            target_values = torch.from_numpy(np.array([e[2] for e in batch], dtype=np.float32)).to(device)

            pred_logits, pred_values = model.forward_batch(states)

            valid_mask = (states[:, 3, :, :].view(-1, BOARD_SIZE * BOARD_SIZE) > 0).float()
            pred_logits = pred_logits - (1 - valid_mask) * 1e9

            policy_loss = -(target_policies * F.log_softmax(pred_logits, dim=1)).sum(dim=1).mean()
            value_loss = F.mse_loss(pred_values, target_values)
            loss = POLICY_LOSS_WEIGHT * policy_loss + value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_policy_loss += policy_loss.item()
            epoch_value_loss += value_loss.item()
            batches += 1

        avg_loss = (epoch_policy_loss + epoch_value_loss) / max(batches, 1)
        losses.append(avg_loss)

        if epoch == 0:
            target_entropy = -(target_policies * (target_policies + 1e-10).log()).sum(dim=1).mean().item()
            target_max = target_policies.max(dim=1)[0].mean().item()
            print(f"  policy target entropy={target_entropy:.4f} max={target_max:.4f}")

        print(f"  Epoch {epoch + 1}/{epochs}  policy_loss={epoch_policy_loss / max(batches, 1):.4f}  "
              f"value_loss={epoch_value_loss / max(batches, 1):.4f}  lr={lr:.2e}")
    return losses


def save_checkpoint(
    model: ModelWrapper,
    optimizer: AdamW,
    buffer,
    global_iter: int,
    tag: str = "",
):
    suffix = f"_{tag}" if tag else ""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    path = os.path.join(CHECKPOINT_DIR, f"model_iter_{global_iter:04d}{suffix}.pt")
    torch.save({
        "model_state_dict": model.net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_iter": global_iter,
    }, path)
    print(f"Checkpoint saved: {path}")

    # Save replay buffer (only keep last N to bound file size)
    buffer_list = list(buffer)
    np.savez(
        BUFFER_CHECKPOINT,
        states=np.stack([e[0] for e in buffer_list]),
        policies=np.stack([e[1] for e in buffer_list]),
        values=np.array([e[2] for e in buffer_list], dtype=np.float32),
        global_iter=np.array(global_iter),
    )
    return path


def load_checkpoint(model: ModelWrapper, optimizer: AdamW, path: str) -> int:
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.net.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint and optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        global_iter = checkpoint.get("global_iter", 0)
    else:
        # Backward compatibility: old checkpoints only contained model.state_dict()
        model.net.load_state_dict(checkpoint)
        global_iter = 0
    print(f"Loaded checkpoint: {path} (global_iter={global_iter})")
    return global_iter


def load_latest_checkpoint(model: ModelWrapper, optimizer: AdamW) -> int:
    if not os.path.isdir(CHECKPOINT_DIR):
        return 0
    files = [f for f in os.listdir(CHECKPOINT_DIR)
             if f.startswith("model_iter_") and f.endswith(".pt") and "_rejected" not in f]
    if not files:
        return 0
    iters = []
    for f in files:
        try:
            it = int(f.split("model_iter_")[1].split("_")[0].split(".")[0])
            iters.append((it, f))
        except Exception:
            continue
    if not iters:
        return 0
    iters.sort()
    latest_iter, latest_name = iters[-1]
    latest = os.path.join(CHECKPOINT_DIR, latest_name)
    return load_checkpoint(model, optimizer, latest)


def load_buffer():
    if not os.path.isfile(BUFFER_CHECKPOINT):
        return build_training_buffer(), 0
    data = np.load(BUFFER_CHECKPOINT)
    buffer = build_training_buffer()
    for s, p, v in zip(data["states"], data["policies"], data["values"]):
        buffer.append((s, p, v))
    global_iter = int(data.get("global_iter", 0))
    print(f"Loaded replay buffer: {len(buffer)} positions (global_iter={global_iter})")
    return buffer, global_iter


def evaluate(new_model: ModelWrapper, old_model: ModelWrapper, num_games: int, simulations: int) -> float:
    """Play `num_games` between new and old, alternating colors. Return new model's win rate."""
    new_player = MCTSPlayer(new_model, simulations=simulations)
    old_player = MCTSPlayer(old_model, simulations=simulations)

    wins = 0
    losses = 0
    draws = 0

    for i in range(num_games):
        board = Board()
        new_is_black = (i % 2 == 0)
        while not board.is_terminal():
            if (board.current_player == Board.BLACK) == new_is_black:
                move = new_player.choose_move(board)
            else:
                move = old_player.choose_move(board)
            board.play(move)
        winner = board.check_win()
        if winner == 0:
            draws += 1
        elif (winner == Board.BLACK) == new_is_black:
            wins += 1
        else:
            losses += 1
        print(f"  eval game {i + 1}/{num_games}: result={_result_str(winner, new_is_black)}", end="\r")
    print()
    win_rate = (wins + 0.5 * draws) / num_games
    print(f"  Eval result: wins={wins} losses={losses} draws={draws}  win_rate={win_rate:.3f}")
    return win_rate


def _result_str(winner, new_is_black: bool) -> str:
    if winner == 0:
        return "draw"
    new_won = (winner == Board.BLACK) == new_is_black
    return "new win" if new_won else "new loss"


def train(iterations: int = 100):
    print(f"Using device: {get_device()}")
    model = ModelWrapper()
    optimizer = make_optimizer(model)
    global_iter = load_latest_checkpoint(model, optimizer)
    buffer, loaded_iter = load_buffer()
    global_iter = max(global_iter, loaded_iter)

    for it in range(global_iter, global_iter + iterations):
        print(f"\n=== Iteration {it + 1} ===")

        # Cosine LR using absolute iteration so resume doesn't reset schedule
        if COSINE_DECAY:
            lr = cosine_lr(it, LEARNING_RATE, LR_MIN, COSINE_T_MAX_ITERS)
        else:
            lr = LEARNING_RATE
        print(f"  Learning rate: {lr:.2e}")

        # Self-play with MCTS
        examples = generate_self_play_data(
            model,
            SELF_PLAY_GAMES,
            iteration=it,
            total_iters=global_iter + iterations,
        )

        # Augment with 8-fold symmetry
        augmented = []
        for ex in examples:
            augmented.extend(augment_example(*ex))
        buffer.extend(augmented)
        print(f"Buffer size: {len(buffer)} (added {len(examples)} raw, {len(augmented)} augmented)")

        # Train candidate
        old_state = {k: v.clone() for k, v in model.net.state_dict().items()}
        train_on_buffer(model, optimizer, buffer, BATCH_SIZE, EPOCHS_PER_ITER, lr)

        # Evaluate every iteration
        print("Evaluating candidate vs current...")
        old_model = ModelWrapper()
        old_model.net.load_state_dict(old_state)
        old_model.net.to(model.device)

        win_rate = evaluate(model, old_model, EVAL_GAMES, EVAL_SIMULATIONS)
        if win_rate >= EVAL_WIN_THRESHOLD:
            print(f"  Accepting new model (win_rate {win_rate:.3f} >= {EVAL_WIN_THRESHOLD})")
            save_checkpoint(model, optimizer, buffer, it + 1)
        else:
            print(f"  Rejecting new model (win_rate {win_rate:.3f} < {EVAL_WIN_THRESHOLD}); rolling back")
            model.net.load_state_dict(old_state)
            save_checkpoint(model, optimizer, buffer, it + 1, tag="rejected")


if __name__ == "__main__":
    train()
