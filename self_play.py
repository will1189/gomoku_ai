"""Self-play data generation using MCTS (AlphaZero style)."""

import numpy as np
from collections import deque
from typing import List, Tuple

from board import Board
from network import ModelWrapper
from mcts import MCTSPlayer
from config import (
    BOARD_SIZE,
    MCTS_TRAIN_SIMULATIONS,
    MCTS_TAU_EXPLORE,
    MCTS_TAU_EXPLORE_STEPS,
    MCTS_C_PUCT,
    MCTS_DIRICHLET_ALPHA,
)


SelfPlayExample = Tuple[np.ndarray, np.ndarray, float]


def map_mcts_policy_to_full_board(moves: Tuple[Tuple[int, int], ...], probs: np.ndarray) -> np.ndarray:
    """Convert sparse (move, prob) list to a full 225-dim policy vector."""
    policy = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=np.float32)
    for move, p in zip(moves, probs):
        policy[move[0] * BOARD_SIZE + move[1]] = p
    return policy


def current_dirichlet_eps(iteration: int, total_iters: int) -> float:
    """Linear schedule: START for first half, END for second half."""
    from config import MCTS_DIRICHLET_EPS_START, MCTS_DIRICHLET_EPS_END, MCTS_DIRICHLET_HALF_FRAC
    frac = (iteration / max(1, total_iters)) if total_iters > 0 else 0.0
    if frac < MCTS_DIRICHLET_HALF_FRAC:
        return MCTS_DIRICHLET_EPS_START
    # Linear interp in second half
    t = (frac - MCTS_DIRICHLET_HALF_FRAC) / max(1e-6, 1 - MCTS_DIRICHLET_HALF_FRAC)
    return MCTS_DIRICHLET_EPS_START + (MCTS_DIRICHLET_EPS_END - MCTS_DIRICHLET_EPS_START) * t


def run_self_play_game(
    model: ModelWrapper,
    simulations: int = MCTS_TRAIN_SIMULATIONS,
    dirichlet_eps: float = 0.25,
    tau_explore: float = MCTS_TAU_EXPLORE,
    tau_explore_steps: int = MCTS_TAU_EXPLORE_STEPS,
) -> List[SelfPlayExample]:
    """Play one self-play game using MCTS and return training examples.

    Temperature: tau = tau_explore for the first tau_explore_steps moves, then 0.
    """
    board = Board()
    player = MCTSPlayer(
        model,
        simulations=simulations,
        c_puct=MCTS_C_PUCT,
        use_dirichlet=True,
        dirichlet_alpha=MCTS_DIRICHLET_ALPHA,
        dirichlet_eps=dirichlet_eps,
    )

    history: List[Tuple[np.ndarray, np.ndarray, int]] = []  # state, policy, current_player

    while not board.is_terminal():
        current_tau = tau_explore if board.move_count < tau_explore_steps else 0.0
        moves, probs = player.get_move_probs(board, temperature=current_tau)
        policy = map_mcts_policy_to_full_board(moves, probs)
        history.append((board.to_tensor().copy(), policy, board.current_player))

        if current_tau <= 0:
            move = moves[int(np.argmax(probs))]
        else:
            move = moves[int(np.random.choice(len(moves), p=probs))]
        board.play(move)

    winner = board.check_win()  # 1, -1, or 0
    examples: List[SelfPlayExample] = []
    for state, policy, player_color in history:
        if winner == 0:
            outcome = 0.0
        else:
            outcome = 1.0 if winner == player_color else -1.0
        examples.append((state, policy, outcome))
    return examples


def generate_self_play_data(
    model: ModelWrapper,
    num_games: int,
    iteration: int = 0,
    total_iters: int = 100,
    simulations: int = MCTS_TRAIN_SIMULATIONS,
) -> List[SelfPlayExample]:
    """Generate data from multiple MCTS self-play games."""
    dirichlet_eps = current_dirichlet_eps(iteration, total_iters)
    all_examples: List[SelfPlayExample] = []
    for i in range(num_games):
        examples = run_self_play_game(model, simulations=simulations, dirichlet_eps=dirichlet_eps)
        all_examples.extend(examples)
        if (i + 1) % 10 == 0:
            print(f"  self-play game {i + 1}/{num_games} finished, total positions: {len(all_examples)}")
    return all_examples


def build_training_buffer(max_size: int = 500000) -> deque:
    return deque(maxlen=max_size)
