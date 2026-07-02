"""Monte Carlo Tree Search for playing against humans."""

import math
import numpy as np
import torch
from typing import Dict, Tuple

from board import Board
from network import ModelWrapper
from config import (
    BOARD_SIZE,
    MCTS_C_PUCT,
    MCTS_SIMULATIONS,
    MCTS_TAU,
    MCTS_DIRICHLET_ALPHA,
    MCTS_DIRICHLET_EPS_START,
)


class MCTSNode:
    __slots__ = ("board", "parent", "move", "children", "P", "N", "W", "Q", "terminal_value")

    def __init__(self, board: Board, parent: "MCTSNode" = None, move: Tuple[int, int] = None, prior: float = 0.0):
        self.board = board
        self.parent = parent
        self.move = move
        self.children: Dict[Tuple[int, int], MCTSNode] = {}
        self.P = prior
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.terminal_value = None  # None if not terminal, else from current-player perspective

    def is_leaf(self) -> bool:
        return len(self.children) == 0 and self.terminal_value is None

    def is_terminal(self) -> bool:
        return self.terminal_value is not None

    def select_child(self, c_puct: float) -> "MCTSNode":
        best_score = -float("inf")
        best_child = None
        sqrt_n = math.sqrt(self.N + 1)
        for child in self.children.values():
            u = c_puct * child.P * sqrt_n / (1 + child.N)
            score = child.Q + u
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    def update(self, value: float):
        self.N += 1
        self.W += value
        self.Q = self.W / self.N

    def expand(self, model: ModelWrapper) -> float:
        """Expand node and return value from current-player perspective."""
        winner = self.board.check_win()
        if winner is not None:
            if winner == 0:
                self.terminal_value = 0.0
            else:
                self.terminal_value = 1.0 if winner == self.board.current_player else -1.0
            return self.terminal_value

        policy, value = model.predict(
            torch.from_numpy(self.board.to_tensor()),
            torch.from_numpy(self.board.valid_moves_mask().flatten()),
        )
        policy = policy.cpu().numpy().reshape(BOARD_SIZE, BOARD_SIZE)

        for move in self.board.valid_moves():
            i, j = move
            new_board = self.board.copy()
            new_board.play(move)
            self.children[move] = MCTSNode(new_board, parent=self, move=move, prior=policy[i, j].item())
        return value

    def backup(self, value: float):
        """Backup value from perspective of player who moved to reach this node."""
        node = self
        while node is not None:
            node.update(value)
            value = -value
            node = node.parent


class MCTSPlayer:
    def __init__(
        self,
        model: ModelWrapper,
        simulations: int = MCTS_SIMULATIONS,
        c_puct: float = MCTS_C_PUCT,
        use_dirichlet: bool = False,
        dirichlet_alpha: float = MCTS_DIRICHLET_ALPHA,
        dirichlet_eps: float = MCTS_DIRICHLET_EPS_START,
    ):
        self.model = model
        self.simulations = simulations
        self.c_puct = c_puct
        self.use_dirichlet = use_dirichlet
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps

    def add_dirichlet_noise(self, root: MCTSNode):
        """Add Dirichlet noise to root prior for exploration (AlphaZero style)."""
        moves = list(root.children.keys())
        if not moves:
            return
        priors = np.array([root.children[m].P for m in moves], dtype=np.float32)
        noise = np.random.dirichlet([self.dirichlet_alpha] * len(moves)).astype(np.float32)
        for idx, move in enumerate(moves):
            root.children[move].P = (1 - self.dirichlet_eps) * priors[idx] + self.dirichlet_eps * noise[idx]

    def search(self, board: Board) -> MCTSNode:
        root = MCTSNode(board.copy())
        # Pre-expand root for better root move probabilities
        root.expand(self.model)

        if self.use_dirichlet:
            self.add_dirichlet_noise(root)

        for _ in range(self.simulations):
            node = root
            # Selection
            while not node.is_leaf() and not node.is_terminal():
                node = node.select_child(self.c_puct)

            # Expansion / evaluation
            if node.is_terminal():
                value = node.terminal_value
            else:
                value = node.expand(self.model)

            # Backup: value is from current-player perspective at node.
            # node.backup expects value from player who moved to reach node,
            # which is -current-player perspective at node.
            node.backup(-value)

        return root

    def get_move_probs(self, board: Board, temperature: float = MCTS_TAU) -> Tuple[Tuple[Tuple[int, int], ...], np.ndarray]:
        root = self.search(board)
        moves = tuple(root.children.keys())
        counts = np.array([root.children[m].N for m in moves], dtype=np.float32)

        if temperature < 1e-4:
            probs = np.zeros_like(counts)
            probs[int(np.argmax(counts))] = 1.0
        else:
            # Use log-space to avoid overflow with small temperatures
            log_counts = np.log(np.maximum(counts, 1.0))
            log_temp = log_counts / temperature
            log_temp -= log_temp.max()
            probs = np.exp(log_temp)
            probs = probs / (probs.sum() + 1e-10)

        return moves, probs

    def choose_move(self, board: Board, temperature: float = MCTS_TAU) -> Tuple[int, int]:
        moves, probs = self.get_move_probs(board, temperature=temperature)
        return moves[int(np.random.choice(len(moves), p=probs))]
