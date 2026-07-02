"""Hyperparameters for Gomoku AI."""

BOARD_SIZE = 15
WIN_LEN = 5

# Neural network
INPUT_CHANNELS = 5
RESIDUAL_BLOCKS = 6
RESIDUAL_FILTERS = 128

# Training
SELF_PLAY_GAMES = 200
LEARNING_RATE = 3e-4
LR_MIN = 1e-6
WEIGHT_DECAY = 1e-4
EPOCHS_PER_ITER = 10
BATCH_SIZE = 256
POLICY_LOSS_WEIGHT = 2.0
CHECKPOINT_DIR = "checkpoints"
BUFFER_CHECKPOINT = "checkpoints/replay_buffer.npz"

# Cosine LR decay
COSINE_DECAY = True
COSINE_T_MAX_ITERS = 100  # total training iterations for one full cycle

# Network replacement gate
EVAL_GAMES = 50            # games per evaluation
EVAL_SIMULATIONS = 200     # MCTS sims per move during eval
EVAL_WIN_THRESHOLD = 0.55  # new network must beat old by this margin
EVAL_EVERY_ITERS = 5       # evaluate every N iterations

# MCTS settings
MCTS_C_PUCT = 1.5

# MCTS for playing with human
MCTS_SIMULATIONS = 800
MCTS_TAU = 0.0  # Deterministic: always pick the move with highest visit count

# MCTS for self-play training
MCTS_TRAIN_SIMULATIONS = 400

# Move sampling temperature schedule during a single self-play game:
# tau = TAU_EXPLORE for the first TAU_EXPLORE_STEPS moves, then 0.
MCTS_TAU_EXPLORE = 1.0
MCTS_TAU_EXPLORE_STEPS = 30

# Dirichlet noise (AlphaZero style, scaled for 15x15 Gomoku)
MCTS_DIRICHLET_ALPHA = 0.03
MCTS_DIRICHLET_EPS_START = 0.25   # used in the first half of training
MCTS_DIRICHLET_EPS_END = 0.03     # used in the second half
MCTS_DIRICHLET_HALF_FRAC = 0.5    # fraction of training when switch happens

# Device auto-detected in code
