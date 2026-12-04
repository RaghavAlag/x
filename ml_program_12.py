# PROGRAM 12: POLICY SEARCH (FROZENLAKE)

import numpy as np, gymnasium as gym, matplotlib.pyplot as plt, seaborn as sns

np.random.seed(42)
env = gym.make("FrozenLake-v1", is_slippery=True)
nS, nA = env.observation_space.n, env.action_space.n
policy = np.ones((nS, nA)) / nA
wins = []

for ep in range(5000):
    s, _ = env.reset(seed=ep)
    episode, done = [], False
    while not done:
        a = np.random.choice(nA, p=policy[s])
        s2, r, term, trunc, _ = env.step(a)
        episode.append((s, a, r))
        s, done = s2, term or trunc
    wins.append(r)
    G, avg = 0, np.mean([r for _, _, r in episode])
    for s, a, r in reversed(episode):
        G = 0.99 * G + r
        policy[s, a] = max(policy[s, a] + 0.1 * (G - avg), 0)
        policy[s] /= policy[s].sum()

score = 0
for ep in range(100):
    s, _ = env.reset(seed=ep)
    done = False
    while not done:
        s, r, term, trunc, _ = env.step(np.argmax(policy[s]))
        done = term or trunc
    score += r
print(f"Success rate over 100 episodes: {score / 100:.2f}")
for s in range(nS):
    print(f"State {s}: {'<v>^'[np.argmax(policy[s])]}")

plt.plot(np.convolve(wins, np.ones(100) / 100, 'valid')); plt.title('Learning curve'); plt.show()
sns.heatmap(policy, annot=True, fmt='.2f', cmap='YlGnBu'); plt.title('Policy'); plt.show()
env.close()
