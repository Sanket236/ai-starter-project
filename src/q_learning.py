"""Tabular Q-learning agent on a GridWorld with convergence loop and policy plot."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
Q_TABLE_PATH = PROJECT_ROOT / "models" / "q_table.npy"
POLICY_IMAGE_PATH = PROJECT_ROOT / "policy.png"


class GridWorld:
    """Discrete 2D grid environment with start, goal, and obstacle cells."""

    ACTION_DELTAS: Dict[int, Tuple[int, int]] = {
        0: (-1, 0),  # Up
        1: (0, 1),   # Right
        2: (1, 0),   # Down
        3: (0, -1),  # Left
    }
    ACTION_ARROWS: Dict[int, str] = {
        0: "↑",
        1: "→",
        2: "↓",
        3: "←",
    }

    def __init__(
        self,
        grid_size: int = 4,
        start: Tuple[int, int] = (0, 0),
        goal: Tuple[int, int] = (3, 3),
        obstacles: Optional[Set[Tuple[int, int]]] = None,
        step_reward: float = -0.1,
        goal_reward: float = 10.0,
        obstacle_reward: float = -10.0,
    ) -> None:
        if grid_size < 2:
            raise ValueError(f"grid_size must be at least 2, got {grid_size}.")
        self.grid_size = grid_size
        self.start = start
        self.goal = goal
        self.obstacles: Set[Tuple[int, int]] = (
            set(obstacles) if obstacles is not None else {(1, 1), (2, 3), (3, 0)}
        )
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.obstacle_reward = obstacle_reward

        if self.start == self.goal:
            raise ValueError("start and goal positions must be different.")
        if self.start in self.obstacles or self.goal in self.obstacles:
            raise ValueError("start and goal cannot overlap obstacles.")

        self.current_pos: Tuple[int, int] = self.start

    @property
    def num_states(self) -> int:
        return self.grid_size * self.grid_size

    @property
    def num_actions(self) -> int:
        return len(self.ACTION_DELTAS)

    def state_to_index(self, row: int, col: int) -> int:
        return row * self.grid_size + col

    def index_to_state(self, state_idx: int) -> Tuple[int, int]:
        return divmod(state_idx, self.grid_size)

    def get_valid_states(self) -> List[int]:
        valid: List[int] = []
        row = 0
        while row < self.grid_size:
            col = 0
            while col < self.grid_size:
                pos = (row, col)
                if pos != self.goal and pos not in self.obstacles:
                    valid.append(self.state_to_index(row, col))
                col += 1
            row += 1
        return valid

    def reset(
        self,
        exploring_start: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        if exploring_start:
            generator = rng if rng is not None else np.random.default_rng()
            state_idx = int(generator.choice(self.get_valid_states()))
            self.current_pos = self.index_to_state(state_idx)
            return state_idx

        self.current_pos = self.start
        return self.state_to_index(self.start[0], self.start[1])

    def step(self, action: int) -> Tuple[int, float, bool]:
        if action not in self.ACTION_DELTAS:
            raise ValueError(f"Invalid action {action}.")

        dr, dc = self.ACTION_DELTAS[action]
        row, col = self.current_pos
        next_row = max(0, min(self.grid_size - 1, row + dr))
        next_col = max(0, min(self.grid_size - 1, col + dc))
        next_pos = (next_row, next_col)
        self.current_pos = next_pos
        next_state = self.state_to_index(next_row, next_col)

        if next_pos == self.goal:
            return next_state, self.goal_reward, True
        if next_pos in self.obstacles:
            return next_state, self.obstacle_reward, True
        return next_state, self.step_reward, False


class QLearningAgent:
    """Tabular Q-learning agent with epsilon-greedy exploration."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int = 42,
    ) -> None:
        if num_states <= 0 or num_actions <= 0:
            raise ValueError("num_states and num_actions must be positive.")
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1].")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError("gamma must be in [0, 1].")

        self.num_states = num_states
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed=seed)
        self.q_table = np.zeros((num_states, num_actions), dtype="float64")

    def choose_action(self, state: int, greedy: bool = False) -> int:
        """Select an action using an epsilon-greedy policy."""
        if not greedy and float(self.rng.random()) < self.epsilon:
            return int(self.rng.integers(0, self.num_actions))
        return int(np.argmax(self.q_table[state]))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> float:
        """Apply the Q-learning update rule and return the absolute Q-value change."""
        old_q = float(self.q_table[state, action])
        best_next_q = 0.0 if done else float(np.max(self.q_table[next_state]))
        td_target = reward + self.gamma * best_next_q
        new_q = old_q + self.alpha * (td_target - old_q)
        self.q_table[state, action] = new_q
        return abs(new_q - old_q)

    def decay_epsilon(self) -> None:
        """Decay exploration rate down to epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def extract_policy(self) -> np.ndarray:
        """Return the greedy argmax action index for every state."""
        return np.argmax(self.q_table, axis=1)


def train_until_convergence(
    env: GridWorld,
    agent: QLearningAgent,
    max_episodes: int = 5000,
    max_steps_per_episode: int = 50,
    tolerance: float = 1e-3,
    patience: int = 50,
) -> Dict[str, Any]:
    """Run training episodes until Q-table updates remain below tolerance for patience episodes."""
    stable_episodes = 0
    episode = 0
    converged = False
    last_max_delta = float("inf")

    while episode < max_episodes:
        prev_q_table = agent.q_table.copy()
        state = env.reset(exploring_start=True, rng=agent.rng)
        step_count = 0
        done = False

        while step_count < max_steps_per_episode and not done:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            step_count += 1

        agent.decay_epsilon()
        last_max_delta = float(np.max(np.abs(agent.q_table - prev_q_table)))
        episode += 1

        if last_max_delta < tolerance and agent.epsilon <= agent.epsilon_min:
            stable_episodes += 1
            if stable_episodes >= patience:
                converged = True
                break
        else:
            stable_episodes = 0

    return {
        "episodes_run": episode,
        "converged": converged,
        "final_max_delta": round(last_max_delta, 6),
        "final_epsilon": round(agent.epsilon, 4),
    }


def build_arrow_grid(env: GridWorld, policy: np.ndarray) -> List[List[str]]:
    """Map argmax policy actions onto a 2D grid of arrow symbols."""
    action_grid = policy.reshape(env.grid_size, env.grid_size)
    arrows: List[List[str]] = []
    row = 0
    while row < env.grid_size:
        row_symbols: List[str] = []
        col = 0
        while col < env.grid_size:
            pos = (row, col)
            if pos == env.goal:
                row_symbols.append("G")
            elif pos in env.obstacles:
                row_symbols.append("X")
            else:
                row_symbols.append(env.ACTION_ARROWS[int(action_grid[row, col])])
            col += 1
        arrows.append(row_symbols)
        row += 1
    return arrows


def plot_policy_grid(
    env: GridWorld,
    arrow_grid: List[List[str]],
    output_path: Path = POLICY_IMAGE_PATH,
) -> Path:
    """Plot the GridWorld with policy arrows via matplotlib annotate and save as PNG."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, env.grid_size)
    ax.set_ylim(env.grid_size, 0)
    ax.set_aspect("equal")

    row = 0
    while row < env.grid_size:
        col = 0
        while col < env.grid_size:
            pos = (row, col)
            symbol = arrow_grid[row][col]
            if pos == env.goal:
                face, text_color, size = "#d1fae5", "#065f46", 20
            elif pos in env.obstacles:
                face, text_color, size = "#fee2e2", "#991b1b", 20
            elif pos == env.start:
                face, text_color, size = "#dbeafe", "#1e3a8a", 26
            else:
                face, text_color, size = "#f9fafb", "#111827", 26

            ax.add_patch(
                patches.Rectangle((col, row), 1, 1, linewidth=1.5, edgecolor="#374151", facecolor=face)
            )
            ax.annotate(
                symbol,
                xy=(col + 0.5, row + 0.5),
                ha="center",
                va="center",
                fontsize=size,
                fontweight="bold",
                color=text_color,
            )
            if pos == env.start:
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

    ticks = np.arange(env.grid_size) + 0.5
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(i) for i in range(env.grid_size)])
    ax.set_yticklabels([str(i) for i in range(env.grid_size)])
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title("Learned Q-Learning Policy Grid (S=Start, G=Goal, X=Obstacle)", fontsize=11, pad=12)
    ax.tick_params(length=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    env = GridWorld()
    agent = QLearningAgent(num_states=env.num_states, num_actions=env.num_actions)
    stats = train_until_convergence(env, agent)

    Q_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(Q_TABLE_PATH, agent.q_table)

    policy = agent.extract_policy()
    arrow_grid = build_arrow_grid(env, policy)
    image_path = plot_policy_grid(env, arrow_grid, output_path=POLICY_IMAGE_PATH)

    print(f"Training summary: {stats}")
    print(f"Saved Q-table to: {Q_TABLE_PATH}")
    print(f"Saved policy plot to: {image_path}")
    print("Learned policy:")
    row = 0
    while row < len(arrow_grid):
        print("  " + " ".join(arrow_grid[row]))
        row += 1


if __name__ == "__main__":
    main()
