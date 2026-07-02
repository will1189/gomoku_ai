"""Efficient Gomoku board representation and rule engine."""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional
from config import BOARD_SIZE, WIN_LEN


class Board:
    """15x15 Gomoku board."""

    EMPTY = 0
    BLACK = 1
    WHITE = -1

    def __init__(self, size: int = BOARD_SIZE):
        self.size = size
        self.state = np.zeros((size, size), dtype=np.int8)
        self.current_player = self.BLACK
        self.last_move: Optional[Tuple[int, int]] = None
        self.move_count = 0

    def copy(self) -> Board:
        b = Board(self.size)
        b.state = self.state.copy()
        b.current_player = self.current_player
        b.last_move = self.last_move
        b.move_count = self.move_count
        return b

    def valid_moves(self) -> List[Tuple[int, int]]:
        return [(i, j) for i in range(self.size) for j in range(self.size) if self.state[i, j] == 0]

    def valid_moves_mask(self) -> np.ndarray:
        return (self.state == 0).astype(np.float32)

    def is_valid(self, move: Tuple[int, int]) -> bool:
        i, j = move
        return 0 <= i < self.size and 0 <= j < self.size and self.state[i, j] == 0

    def play(self, move: Tuple[int, int]) -> bool:
        if not self.is_valid(move):
            return False
        i, j = move
        self.state[i, j] = self.current_player
        self.last_move = move
        self.current_player = -self.current_player
        self.move_count += 1
        return True

    def undo(self, move: Tuple[int, int]):
        i, j = move
        self.state[i, j] = 0
        self.current_player = -self.current_player
        self.move_count -= 1

    def check_win_at(self, i: int, j: int) -> bool:
        player = self.state[i, j]
        if player == 0:
            return False
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
        for di, dj in directions:
            count = 1
            for sign in (1, -1):
                ni, nj = i + sign * di, j + sign * dj
                while 0 <= ni < self.size and 0 <= nj < self.size and self.state[ni, nj] == player:
                    count += 1
                    ni += sign * di
                    nj += sign * dj
            if count >= WIN_LEN:
                return True
        return False

    def check_win(self) -> Optional[int]:
        if self.last_move is None:
            return None
        if self.check_win_at(*self.last_move):
            # last_move was played by previous player
            return -self.current_player
        if self.move_count >= self.size * self.size:
            return 0  # Draw
        return None

    def is_terminal(self) -> bool:
        return self.check_win() is not None

    def to_tensor(self) -> np.ndarray:
        """Return (INPUT_CHANNELS, size, size) feature tensor."""
        current = (self.state == self.current_player).astype(np.float32)
        opponent = (self.state == -self.current_player).astype(np.float32)
        last = np.zeros((self.size, self.size), dtype=np.float32)
        if self.last_move is not None:
            last[self.last_move] = 1.0
        valid = self.valid_moves_mask()
        color = np.full((self.size, self.size), self.current_player, dtype=np.float32)
        return np.stack([current, opponent, last, valid, color], axis=0)

    def __str__(self) -> str:
        symbols = {0: '.', 1: 'X', -1: 'O'}
        header = "   " + " ".join(f"{c:2d}" for c in range(self.size))
        lines = [header]
        for i in range(self.size):
            lines.append(f"{i:2d}  " + " ".join(symbols[self.state[i, j]] for j in range(self.size)))
        return "\n".join(lines)
