
```python
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque


# ===============================
# 1. 环境
# ===============================

class GridWorld:

    def __init__(self, size=3):

        self.size = size
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)

        self.action_space = 4

    def reset(self):
        return self.start

    def step(self, state, action):

        x, y = state

        if action == 0:  # up
            x -= 1
        elif action == 1:  # down
            x += 1
        elif action == 2:  # left
            y -= 1
        elif action == 3:  # right
            y += 1

        x = max(0, min(self.size - 1, x))
        y = max(0, min(self.size - 1, y))

        next_state = (x, y)

        if next_state == self.goal:
            return next_state, 10, True
        else:
            return next_state, -1, False

    def state_to_index(self, state):
        return state[0] * self.size + state[1]
```
## Q-Learning
因为早期的Q-Table是不准确的，所以在选择动作时要考虑：探索和利用。

前期通过一定概率的探索，去选择动作，后期Q表逐渐明确后则需要慢慢降低探索概率，转为利用最优的选择。

探索和利用可以防止陷入局部最优。

```python
# ===============================
# 2. Q-Learning Agent
# ===============================

class QLearningAgent:

    def __init__(self, state_size, action_size,
                 lr=0.1, gamma=0.9,
                 epsilon=1.0, epsilon_decay=0.995,
                 epsilon_min=0.05):

        self.q_table = np.zeros((state_size, action_size))

        self.lr = lr
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.action_size = action_size

    def choose_action(self, state):

        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)

        return np.argmax(self.q_table[state])

    def update(self, s, a, r, s_next, done):

        target = r

        if not done:
            target += self.gamma * np.max(self.q_table[s_next])

        self.q_table[s, a] += self.lr * (target - self.q_table[s, a])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
```

## DQN
当状态太多时，需要使用神经网络来代替Q-Table。
DQN 设计两个网络（Q network + Target network）的根本原因是为了让训练目标更稳定，否则训练很容易发散。

核心问题是：如果目标值本身也在被同一个网络不断改变，学习过程就会变成“追着一个不断移动的目标跑”。


```python

# ===============================
# 3. DQN 网络
# ===============================

class QNetwork(nn.Module):

    def __init__(self, state_dim, action_dim):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)


# ===============================
# 4. DQN Agent
# ===============================

class DQNAgent:

    def __init__(self, state_dim, action_dim,
                 gamma=0.9, lr=0.001,
                 epsilon=1.0, epsilon_decay=0.995,
                 epsilon_min=0.05,
                 memory_size=2000,
                 batch_size=32):

        self.gamma = gamma
        self.batch_size = batch_size

        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        self.action_dim = action_dim

        self.q_net = QNetwork(state_dim, action_dim)
        self.target_net = QNetwork(state_dim, action_dim)

        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

        self.memory = deque(maxlen=memory_size)

        self.loss_fn = nn.MSELoss()

    def choose_action(self, state):

        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        state = torch.FloatTensor(state)

        with torch.no_grad():
            q_values = self.q_net(state)

        return torch.argmax(q_values).item()

    def store(self, s, a, r, s_next, done):

        self.memory.append((s, a, r, s_next, done))

    def train(self):

        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        # (bs, action_dim)
        q_values = self.q_net(states)
        # 取出实际执行的动作对应的模型预测Q值 (bs, 1)
        q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze()
        # 计算下一个状态的最大Q值
        next_q = self.target_net(next_states).max(1)[0]
        # 获得target_net计算出来的该位置的q值
        target = rewards + self.gamma * next_q * (1 - dones)
        # 和模型计算出来的q值求差计算损失
        loss = self.loss_fn(q_value, target.detach())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# ===============================
# 5. 通用训练函数
# ===============================

def train(env, agent, episodes=500, target_update=20):

    for episode in range(episodes):

        state = env.reset()

        while True:

            if isinstance(agent, QLearningAgent):
                s = env.state_to_index(state)
                action = agent.choose_action(s)
            else:
                action = agent.choose_action(state)

            next_state, reward, done = env.step(state, action)

            if isinstance(agent, QLearningAgent):

                s_next = env.state_to_index(next_state)
                agent.update(s, action, reward, s_next, done)

            else:

                agent.store(state, action, reward, next_state, done)
                agent.train()

                if episode % target_update == 0:
                    agent.update_target()

            state = next_state

            if done:
                break

        agent.decay_epsilon()


# ===============================
# 6. 测试策略
# ===============================

def test(env, agent):

    state = env.reset()

    path = [state]

    while state != env.goal:

        if isinstance(agent, QLearningAgent):

            s = env.state_to_index(state)
            action = np.argmax(agent.q_table[s])

        else:

            state_tensor = torch.FloatTensor(state)

            with torch.no_grad():
                action = torch.argmax(agent.q_net(state_tensor)).item()

        state, _, _ = env.step(state, action)

        path.append(state)

    return path


# ===============================
# 7. 运行示例
# ===============================

env = GridWorld()

state_size = env.size * env.size
action_size = env.action_space

print("训练 Q-Learning...")
ql_agent = QLearningAgent(state_size, action_size)
train(env, ql_agent)

print("QLearning Path:", test(env, ql_agent))


print("训练 DQN...")
dqn_agent = DQNAgent(2, action_size)
train(env, dqn_agent)

print("DQN Path:", test(env, dqn_agent))

```