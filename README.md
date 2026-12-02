# Implementation of Q-Learning Control Algorithm using Gymnasium

---

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement

The FrozenLake environment consists of frozen tiles, holes, a starting position, and a goal state. The agent must learn the best path to reach the goal without falling into holes.

The objective of this experiment is to:

1. Create an 8 × 8 FrozenLake environment using Gymnasium.
2. Initialize a Q-table with zeros.
3. Select actions using the epsilon-greedy policy.
4. Update Q-values using the Q-Learning update rule.
5. Train the agent over multiple episodes.
6. Learn an optimal policy to reach the goal.
7. Display the final Q-table, estimated state-value function, learned policy, and learning curve.

---

## Software Requirements

- Python 3.x
- Gymnasium
- NumPy
- Matplotlib

### Installation

```bash
pip install gymnasium numpy matplotlib
```

---

## Environment Description

**FrozenLake-v1** is a reinforcement learning environment provided by Gymnasium.

In this experiment, an 8 × 8 grid is used, which contains 64 states.

The environment consists of four types of tiles:

| Symbol | Description |
|---|---|
| S | Starting position |
| F | Frozen surface |
| H | Hole |
| G | Goal |

### Environment Grid (8 × 8)

```text
S F F F F F F F
F F F F F F F F
F H F F F F F F
F F F H F F F F
F F F F F H F F
F H F F F F H F
F H F F H F H F
F F F H F F F G
```

The agent can perform four actions:

| Action | Direction |
|---|---|
| 0 | Left |
| 1 | Down |
| 2 | Right |
| 3 | Up |

The agent receives:

- Reward 1 when it reaches the goal.
- Reward 0 when it moves on frozen tiles or falls into a hole.

In this experiment, `is_slippery=False` is used, meaning the agent moves in the selected direction without random slipping.

---

## Theory

Q-Learning is a model-free reinforcement learning algorithm that learns the optimal action-value function directly.

The action-value function \(Q(s,a)\) represents the expected return obtained when the agent takes action \(a\) in state \(s\) and follows the optimal policy afterward.

The Q-Learning update rule is:

\[
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha
\left[
R_{t+1}+\gamma\max_a Q(S_{t+1},a)-Q(S_t,A_t)
\right]
\]

### Parameters

| Symbol | Meaning |
|---|---|
| \(S_t\) | Current state |
| \(A_t\) | Current action |
| \(R_{t+1}\) | Reward received after taking an action |
| \(S_{t+1}\) | Next state |
| \(\alpha\) | Learning rate |
| \(\gamma\) | Discount factor |
| \(Q(s,a)\) | Action-value function |
| \(\max_a Q(S_{t+1},a)\) | Maximum action value in the next state |

---

## Epsilon-Greedy Action Selection

During training, the agent uses epsilon-greedy action selection.

- **Exploration:** With probability \(\epsilon\), the agent selects a random action.
- **Exploitation:** With probability \(1-\epsilon\), the agent selects the action with the highest Q-value.

The action selection rule is:

\[
a =
\begin{cases}
\text{Random action}, & \text{with probability }\epsilon\\
\arg\max_a Q(s,a), & \text{with probability }1-\epsilon
\end{cases}
\]

### Epsilon Decay

The epsilon value gradually decreases during training.

\[
\epsilon=\max(\epsilon_{\min},\epsilon\times\epsilon_{decay})
\]

Initially, the agent explores more actions. As training progresses, it gradually exploits the knowledge learned from previous episodes.

---

## Algorithm

1. Start the program.
2. Import Gymnasium, NumPy, and Matplotlib libraries.
3. Create the 8 × 8 FrozenLake environment.
4. Initialize the Q-table with zeros.
5. Set the learning rate, discount factor, epsilon, and number of episodes.
6. Reset the environment and obtain the initial state.
7. Select an action using the epsilon-greedy policy.
8. Perform the selected action in the environment.
9. Observe the next state and reward.
10. Update the Q-table using the Q-Learning update rule.
11. Repeat the process until the episode terminates or reaches the maximum number of steps.
12. Reduce epsilon after each episode.
13. Repeat the training process for 100000 episodes.
14. Extract the learned policy using the maximum Q-values.
15. Calculate the estimated state-value function.
16. Display the final Q-table, state-value function, and learned policy.
17. Calculate the average reward over the last 1000 episodes.
18. Plot the learning curve.
19. Stop the program.

## Python Program

```python

# -------------------------------------------------
# Q-Learning Training
# -------------------------------------------------
# Write your code here

# -------------------------------------------------
# 6x6 FrozenLake Environment Setup & Training
# -------------------------------------------------

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Define a custom 6x6 map layout
# S: Start, F: Frozen, H: Hole, G: Goal
custom_map_6x6 = [
    "SFFFFF",
    "FHFHFF",
    "FFFHFF",
    "FHFFHF",
    "FHFHFF",
    "FHFHFG"
]

env_6x6 = gym.make("FrozenLake-v1", desc=custom_map_6x6, is_slippery=True)

n_states_6x6 = env_6x6.observation_space.n
n_actions_6x6 = env_6x6.action_space.n
# Hyperparameters tuned for even better/faster propagation on 6x6 grid
learning_rate = 0.08    # Slightly lower to handle stochastic slips smoothly
gamma = 0.995           # Higher discount factor to better propagate rewards over longer paths

epsilon = 1.0
epsilon_min = 0.01      # Lower minimum epsilon to allow near-pure exploitation at the end
epsilon_decay = 0.9992  # Decays slightly faster to transition to exploitation sooner once paths are found

num_episodes = 40000    # We can reduce episodes since learning propagates more efficiently
# Re-initialize Q-table and environment
env_6x6 = gym.make("FrozenLake-v1", desc=custom_map_6x6, is_slippery=True)
Q_6x6 = np.zeros((n_states_6x6, n_actions_6x6))

def choose_action_6x6(state, epsilon):
    if np.random.random() < epsilon:
        return env_6x6.action_space.sample()
    # Handle tie-breaking randomly instead of always choosing the first index (0/Left)
    q_values = Q_6x6[state]
    return int(np.random.choice(np.flatnonzero(q_values == q_values.max())))

episode_rewards_6x6 = []
curr_epsilon = epsilon

for episode in range(num_episodes):
    state, _ = env_6x6.reset()
    total_reward = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = choose_action_6x6(state, curr_epsilon)
        next_state, reward, terminated, truncated, _ = env_6x6.step(action)

        # Bellman Equation update
        best_next_action = np.max(Q_6x6[next_state])
        td_target = reward + gamma * best_next_action * (not terminated)
        Q_6x6[state, action] += learning_rate * (td_target - Q_6x6[state, action])

        state = next_state
        total_reward += reward

    episode_rewards_6x6.append(total_reward)
    curr_epsilon = max(epsilon_min, curr_epsilon * epsilon_decay)

    if (episode + 1) % 5000 == 0:
        print(f"Episode {episode+1}/{num_episodes} - Last 1000 avg reward: {np.mean(episode_rewards_6x6[-1000:]):.4f} (Epsilon: {curr_epsilon:.3f})")
# Reshaped Display Functions
def print_value_function_6x6(q_table):
    values = np.max(q_table, axis=1)
    print("\nEstimated 6x6 State-Value Function:")
    print(np.round(values.reshape(6, 6), 3))

def print_policy_6x6(q_table):
    policy = np.argmax(q_table, axis=1)
    action_symbols = {0: "L", 1: "D", 2: "R", 3: "U"}
    policy_grid = np.array([
        action_symbols[action] for action in policy
    ]).reshape(6, 6)
    print("\nLearned 6x6 Policy:")
    print(policy_grid)
    # Output Results dynamically using the updated Q-table
print("Name: Saran Sadasivam")
print("Reg no:212225040385")
print("\nFinal 6x6 Q-table (Sample of first 5 states):")
print(np.round(Q_6x6[:5], 3))

# Re-extract and display current values
print_value_function_6x6(Q_6x6)
print_policy_6x6(Q_6x6)

average_reward_6x6 = np.mean(episode_rewards_6x6[-1000:])
print("\nAverage reward over last 1000 episodes (6x6):", average_reward_6x6)
# -------------------------------------------------
# Plot Learning Curve (6x6)
# -------------------------------------------------
print("Name: Saran Sadasivam")
print("Reg no:212225040385")
window = 1000
moving_average_6x6 = np.convolve(
    episode_rewards_6x6,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(moving_average_6x6)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning Curve - FrozenLake (6x6)")
plt.grid(True)
plt.show()

env_6x6.close()




```
---

## Output
Final Q-table:

<img width="333" height="156" alt="image" src="https://github.com/user-attachments/assets/5bea7e8e-696f-46ba-892e-d4c13e2f9991" />




Estimated State-Value Function:

<img width="342" height="132" alt="image" src="https://github.com/user-attachments/assets/341f7d46-679f-4ebe-b6f2-20038f8a6af6" />





Learned Policy:


<img width="261" height="125" alt="image" src="https://github.com/user-attachments/assets/f4936088-c52a-4a1f-922f-bb5f98ba6da5" />



Average reward over last 1000 episodes: 

<img width="392" height="30" alt="image" src="https://github.com/user-attachments/assets/86023e91-4269-4f0e-9870-2bdc78a76bc6" />

Plot Learning Curve:


<img width="672" height="487" alt="image" src="https://github.com/user-attachments/assets/a45d1ef9-e291-4e31-81ff-4e9d27e4c994" />

```


```
 ## Result


Thus, the Q-Learning control algorithm was successfully implemented using the Gymnasium FrozenLake-v1 8 × 8 environment.

The agent learned the action-value function through repeated interaction with the environment using the epsilon-greedy policy.

The final Q-table, estimated state-value function, learned policy, average reward, and learning curve were obtained.



---

## Inference

```text

1. Q-Learning is a model-free reinforcement learning algorithm.
2. The Q-table stores the estimated values of state-action pairs.
3. Epsilon-greedy action selection balances exploration and exploitation.
4. The learning rate controls how quickly the Q-values are updated.
5. The discount factor determines the importance of future rewards.
6. Epsilon decay gradually reduces random action selection.
7. The learned policy helps the agent choose suitable actions to reach the goal while avoiding holes.
8. The learning curve helps to understand the improvement in the agent's performance.

**Conclusion:** Q-Learning enables an agent to learn an optimal action-value function through repeated interaction with the environment without requiring prior knowledge of its transition probabilities.
```

---

