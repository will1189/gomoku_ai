"""Command-line interface to play against the trained AI using MCTS."""

import argparse
import os

import torch

from board import Board
from config import CHECKPOINT_DIR, MCTS_SIMULATIONS
from mcts import MCTSPlayer
from network import ModelWrapper, get_device


def parse_move(text: str) -> tuple[int, int] | None:
    try:
        parts = text.strip().split()
        if len(parts) != 2:
            return None
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def find_latest_checkpoint() -> str | None:
    if not os.path.isdir(CHECKPOINT_DIR):
        return None
    files = [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith("model_iter_") and f.endswith(".pt")]
    if not files:
        return None
    files.sort()
    return os.path.join(CHECKPOINT_DIR, files[-1])


def main():
    parser = argparse.ArgumentParser(description="Play Gomoku against the trained AI.")
    parser.add_argument("--model", type=str, default=None, help="Path to a specific checkpoint .pt file")
    parser.add_argument("--simulations", type=int, default=MCTS_SIMULATIONS, help="MCTS simulations per move")
    args = parser.parse_args()

    print(f"Using device: {get_device()}")
    model = ModelWrapper()

    checkpoint_path = args.model
    if checkpoint_path is None:
        checkpoint_path = find_latest_checkpoint()

    if checkpoint_path and os.path.isfile(checkpoint_path):
        model.load(checkpoint_path)
        print(f"Loaded model: {checkpoint_path}")
    else:
        print("No checkpoint found; using randomly initialized model.")

    ai_player = MCTSPlayer(model, simulations=args.simulations)

    board = Board()
    human_color = None
    while human_color not in ("b", "w", "B", "W"):
        human_color = input("Choose your color (b/w, b first): ").strip().lower()
    human_color = Board.BLACK if human_color == "b" else Board.WHITE
    ai_color = -human_color

    print("\nEnter moves as 'row col' (0-indexed). Type 'quit' to exit.\n")
    print(board)

    while not board.is_terminal():
        if board.current_player == human_color:
            move = None
            while move is None:
                text = input("Your move: ").strip()
                if text.lower() == "quit":
                    return
                move = parse_move(text)
                if move is None or not board.is_valid(move):
                    print("Invalid move, try again.")
                    move = None
            board.play(move)
        else:
            print("AI is thinking...")
            move = ai_player.choose_move(board)
            board.play(move)
            print(f"AI plays: {move[0]} {move[1]}")

        print(board)
        winner = board.check_win()
        if winner is not None:
            if winner == 0:
                print("Draw!")
            elif winner == human_color:
                print("You win!")
            else:
                print("AI wins!")


if __name__ == "__main__":
    main()
