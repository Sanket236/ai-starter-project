"""Train a Q-learning GridWorld agent and export the learned policy as policy.png."""

from pathlib import Path
from typing import Dict, List, Set, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
Q_TABLE_PATH = PROJECT_ROOT / "models" / "q_table.npy"
POLICY_IMAGE_PATH = PROJECT_ROOT / "policy.png"

GRID_SIZE = 4
START_STATE: Tuple[int, int] = (0, 0)
GOAL_STATE: Tuple[int, int] = (3, 3)
OBSTACLE_STATES: Set[Tuple[int, int]] = {(1, 1), (2, 3), (3, 0)}

# Action index -> (row_delta, col_delta)
ACTION_DELTAS: Dict[int, Tuple[int, int]] = {
    0: (-1, 0),  # Up
    1: (0, 1),   # Right
    2: (1, 0),   # Down
    3: (0, -1),  # Left
}

# Step 2: Map actions to arrow symbols
ACTION_ARROWS: Dict[int, str] = {
    0: "↑",
    1: "→",
    2: "↓",
    3: "←",
}


def state_to_index(row: int, col: int, grid_size: int = GRID_SIZE) -> int:
    """Convert (row, col) grid coordinates into a flat state index."""
    return row * grid_size + col


def index_to_state(state_idx: int, grid_size: int = GRID_SIZE) -> Tuple[int, int]:
    """Convert a flat state index back to (row, col) grid coordinates."""
    return divmod(state_idx, grid_size)


def step_environment(
    row: int,
    col: int,
    action: int,
    grid_size: int = GRID_SIZE,
) -> Tuple[int, int, float, bool]:
    """Apply one action on the GridWorld and return (next_row, next_col, reward, done)."""
    if action not in ACTION_DELTAS:
        raise ValueError(f"Invalid action {action}. Expected one of {list(ACTION_DELTAS.keys())}.")

    dr, dc = ACTION_DELTAS[action]
    next_row = max(0, min(grid_size - 1, row + dr))
    next_col = max(0, min(grid_size - 1, col + dc))
    next_pos = (next_row, next_col)

    if next_pos == GOAL_STATE:
        return next_row, next_col, 10.0, True
    if next_pos in OBSTACLE_STATES:
        return next_row, next_col, -10.0, True
    return next_row, next_col, -0.1, False


def get_valid_start_indices(grid_size: int = GRID_SIZE) -> List[int]:
    """Return flat indices of all non-terminal states."""
    valid_states: List[int] = []
    row = 0
    while row < grid_size:
        col = 0
        while col < grid_size:
            pos = (row, col)
            if pos != GOAL_STATE and pos not in OBSTACLE_STATES:
                valid_states.append(state_to_index(row, col, grid_size))
            col += 1
        row += 1
    return valid_states


def train_q_learning(
    grid_size: int = GRID_SIZE,
    episodes: int = 1500,
    max_steps: int = 50,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon_start: float = 1.0,
    epsilon_min: float = 0.05,
    epsilon_decay: float = 0.995,
    seed: int = 42,
) -> np.ndarray:
    """Train tabular Q-learning with exploring starts and return the learned Q-table."""
    if episodes <= 0 or max_steps <= 0:
        raise ValueError("episodes and max_steps must be positive integers.")

    rng = np.random.default_rng(seed=seed)
    num_states = grid_size * grid_size
    num_actions = len(ACTION_DELTAS)
    q_table = np.zeros((num_states, num_actions), dtype="float64")
    valid_starts = get_valid_start_indices(grid_size)
    epsilon = epsilon_start

    episode = 0
    while episode < episodes:
        # Random non-terminal start ensures every cell learns an optimal action
        state = int(rng.choice(valid_starts))
        step_count = 0
        done = False

        while step_count < max_steps and not done:
            row, col = index_to_state(state, grid_size)

            if float(rng.random()) < epsilon:
                action = int(rng.integers(0, num_actions))
            else:
                action = int(np.argmax(q_table[state]))

            next_row, next_col, reward, done = step_environment(row, col, action, grid_size)
            next_state = state_to_index(next_row, next_col, grid_size)

            best_next_q = 0.0 if done else float(np.max(q_table[next_state]))
            td_target = reward + gamma * best_next_q
            q_table[state, action] += alpha * (td_target - q_table[state, action])

            state = next_state
            step_count += 1

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        episode += 1

    return q_table


def extract_greedy_policy(
    q_table: np.ndarray,
    grid_size: int = GRID_SIZE,
) -> Tuple[np.ndarray, List[List[str]]]:
    """Extract the argmax action index per state and map each action to an arrow symbol."""
    expected_states = grid_size * grid_size
    if q_table.ndim != 2 or q_table.shape[0] != expected_states:
        raise ValueError(
            f"Expected Q-table with shape ({expected_states}, num_actions), got {q_table.shape}."
        )

    # Step 1: Extract the argmax action for each state
    best_actions = np.argmax(q_table, axis=1).reshape(grid_size, grid_size)

    # Step 2: Map actions to arrow symbols
    arrow_grid: List[List[str]] = []
    row = 0
    while row < grid_size:
        row_symbols: List[str] = []
        col = 0
        while col < grid_size:
            pos = (row, col)
            if pos == GOAL_STATE:
                row_symbols.append("G")
            elif pos in OBSTACLE_STATES:
                row_symbols.append("X")
            else:
                action_idx = int(best_actions[row, col])
                row_symbols.append(ACTION_ARROWS[action_idx])
            col += 1
        arrow_grid.append(row_symbols)
        row += 1

    return best_actions, arrow_grid


def plot_and_save_policy(
    arrow_grid: List[List[str]],
    output_path: Path = POLICY_IMAGE_PATH,
    grid_size: int = GRID_SIZE,
) -> Path:
    """Plot the GridWorld policy with matplotlib annotate and save as policy.png."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, grid_size)
    ax.set_ylim(grid_size, 0)
    ax.set_aspect("equal")

    row = 0
    while row < grid_size:
        col = 0
        while col < grid_size:
            pos = (row, col)
            symbol = arrow_grid[row][col]

            if pos == GOAL_STATE:
                face_color = "#d1fae5"
                text_color = "#065f46"
                font_size = 20
            elif pos in OBSTACLE_STATES:
                face_color = "#fee2e2"
                text_color = "#991b1b"
                font_size = 20
            elif pos == START_STATE:
                face_color = "#dbeafe"
                text_color = "#1e3a8a"
                font_size = 26
            else:
                face_color = "#f9fafb"
                text_color = "#111827"
                font_size = 26

            cell = patches.Rectangle(
                (col, row),
                1,
                1,
                linewidth=1.5,
                edgecolor="#374151",
                facecolor=face_color,
            )
            ax.add_patch(cell)

            # Step 3: Plot arrow (or terminal marker) using matplotlib's annotate
            ax.annotate(
                symbol,
                xy=(col + 0.5, row + 0.5),
                ha="center",
                va="center",
                fontsize=font_size,
                fontweight="bold",
                color=text_color,
            )

            if pos == START_STATE:
                ax.annotate(
                    "S",
                    xy=(col + 0.14, row + 0.18),
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color="#1d4ed8",
                )

            col += 1
        row += 1

    ticks = np.arange(grid_size) + 0.5
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(i) for i in range(grid_size)])
    ax.set_yticklabels([str(i) for i in range(grid_size)])
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title(
        "Learned Q-Learning Policy Grid (S=Start, G=Goal, X=Obstacle)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(length=0)

    # Step 4: Save the figure as policy.png
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_policy_visualization() -> Path:
    """Load or train the Q-table, extract greedy policy arrows, and save policy.png."""
    try:
        if Q_TABLE_PATH.exists():
            q_table = np.load(Q_TABLE_PATH)
        else:
            q_table = train_q_learning()
            Q_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
            np.save(Q_TABLE_PATH, q_table)

        _, arrow_grid = extract_greedy_policy(q_table, grid_size=GRID_SIZE)
        saved_path = plot_and_save_policy(arrow_grid, output_path=POLICY_IMAGE_PATH)
    except Exception as exc:
        raise RuntimeError(f"Policy visualization failed: {exc}") from exc

    print(f"Saved Q-table to: {Q_TABLE_PATH}")
    print(f"Saved policy visualization to: {saved_path}")
    print("Learned policy grid:")
    row = 0
    while row < len(arrow_grid):
        print("  " + " ".join(arrow_grid[row]))
        row += 1

    return saved_path


if __name__ == "__main__":
    run_policy_visualization()
