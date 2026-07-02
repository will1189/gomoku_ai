"""Quick smoke tests for the Gomoku AI components."""

import torch
from board import Board
from network import ModelWrapper, GomokuNet
from self_play import run_self_play_game
from mcts import MCTSPlayer


def test_board():
    b = Board()
    assert b.current_player == Board.BLACK
    assert b.play((7, 7))
    assert b.current_player == Board.WHITE
    assert not b.play((7, 7))
    print("Board OK")


def test_network():
    net = GomokuNet()
    x = torch.randn(2, 5, 15, 15)
    logits, value = net(x)
    assert logits.shape == (2, 225)
    assert value.shape == (2,)
    print("Network OK")


def test_self_play():
    model = ModelWrapper()
    examples = run_self_play_game(model, simulations=5)
    assert len(examples) > 0
    s, p, v = examples[0]
    assert s.shape == (5, 15, 15)
    assert p.shape == (225,)
    print(f"Self-play OK ({len(examples)} positions)")


def test_mcts():
    model = ModelWrapper()
    player = MCTSPlayer(model, simulations=10)
    board = Board()
    board.play((7, 7))
    move = player.choose_move(board)
    assert board.is_valid(move)
    print(f"MCTS OK, chose {move}")


if __name__ == "__main__":
    test_board()
    test_network()
    test_self_play()
    test_mcts()
