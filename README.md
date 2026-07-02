# Gomoku AI

A Gomoku (Five-in-a-Row) AI implemented with AlphaZero-style training:
- Self-play with **MCTS**
- **CNN + ResNet** policy-value network
- 8-fold board symmetry data augmentation
- New-vs-old network gating
- Persistent replay buffer and optimizer state

## Project Structure

| File | Description |
|------|-------------|
| `board.py` | 15×15 board rules and state tensor generation |
| `network.py` | Lightweight ResNet policy-value network |
| `mcts.py` | MCTS player with Dirichlet noise (for training) |
| `self_play.py` | Self-play data generation |
| `train.py` | Main training loop with evaluation gating |
| `play.py` | Play against the trained AI |
| `config.py` | Hyperparameters |
| `test_smoke.py` | Smoke tests |

## Requirements

```bash
pip install -r requirements.txt
```

For Intel Arc GPUs, install the XPU-enabled PyTorch build or `torch-directml`.

## Training

```bash
python train.py
```

The script automatically loads the latest checkpoint and replay buffer.

## Play against the AI

```bash
python play.py
# or use a specific checkpoint
python play.py --model checkpoints/model_iter_0026.pt
```

Moves are entered as `row col` using 0-based coordinates, e.g. `7 7`.

## Note on Training Results

Due to limited compute resources, the model was **not trained to a strong level** in this repository. The code implements a complete training pipeline, but a production-strength Gomoku AI typically requires significantly more self-play games, larger networks, and longer training runs.

## License

MIT
