import os
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gudhi as gd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 全局参数
# ==================================================
TRAIN_EPISODES = 300
N_ROUNDS_PER_EP = 30
HIDDEN_DIM = 32
LR = 1e-3
GAMMA = 0.9
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.995

PCA_DIM = 5
M_EMBED = 5
TAU = 2
WINDOW_SIZE = 20
STEP_SIZE = 4
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ==================================================
# 1. 三人囚徒困境环境
# ==================================================
class PrisonersDilemma3P:
    def __init__(self):
        self.payoff = np.zeros((2,2,2,3))
        for a in range(2):
            for b in range(2):
                for c in range(2):
                    n_def = a + b + c
                    if n_def == 0:
                        self.payoff[a,b,c] = [3,3,3]
                    elif n_def == 1:
                        rd, rc = 5, 1
                        self.payoff[a,b,c] = [rd if a else rc, rd if b else rc, rd if c else rc]
                    elif n_def == 2:
                        rd, rc = 2, 0
                        self.payoff[a,b,c] = [rd if a else rc, rd if b else rc, rd if c else rc]
                    else:
                        self.payoff[a,b,c] = [1,1,1]
    
    def step(self, actions):
        return self.payoff[actions[0], actions[1], actions[2]]

# ==================================================
# 2. LSTM-DQN 智能体
# ==================================================
class LSTMDQNAgent(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=32, bias_coop=0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)
        self.optimizer = optim.Adam(self.parameters(), lr=LR)
        self.criterion = nn.MSELoss()
        self.bias_coop = bias_coop
        self.h = None
    
    def reset_hidden(self):
        self.h = None
    
    def forward(self, x):
        if self.h is not None:
            self.h = (self.h[0].detach(), self.h[1].detach())
        out, self.h = self.lstm(x.unsqueeze(0), self.h)
        q_values = self.fc(out.squeeze(0))
        q_values[0] += self.bias_coop
        return q_values.squeeze()
    
    def get_hidden(self):
        return self.h[0].squeeze().detach().numpy()

# ==================================================
# 3. 训练流程
# ==================================================
def train_agents():
    env = PrisonersDilemma3P()
    agents = [LSTMDQNAgent() for _ in range(3)]
    epsilon = EPSILON_START
    coop_rates = []

    for ep in range(TRAIN_EPISODES):
        for ag in agents:
            ag.reset_hidden()
        x = torch.zeros(1, 6)
        ep_actions = []

        for t in range(N_ROUNDS_PER_EP):
            actions = []
            with torch.no_grad():
                for ag in agents:
                    q = ag(x.clone())
                    if np.random.random() < epsilon:
                        a = np.random.randint(0, 2)
                    else:
                        a = torch.argmax(q).item()
                    actions.append(a)

            rewards = env.step(actions)
            ep_actions.append(actions)

            for i in range(3):
                ag = agents[i]
                q_train = ag(x.clone())
                with torch.no_grad():
                    max_next_q = torch.max(q_train)
                    target = rewards[i] + GAMMA * max_next_q
                current_q = q_train[actions[i]]
                loss = ag.criterion(current_q, target)
                ag.optimizer.zero_grad()
                loss.backward()
                ag.optimizer.step()

            next_x = torch.zeros(1, 6)
            for i in range(3):
                next_x[0, i*2] = float(actions[i])
                next_x[0, i*2+1] = rewards[i] / 5.0
            x = next_x

        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        coop_rate = np.mean(np.array(ep_actions) == 0)
        coop_rates.append(coop_rate)
        
        if (ep+1) % 100 == 0:
            print(f"   训练第 {ep+1} 轮，合作率: {coop_rate:.2%}")

    return agents, coop_rates

# ==================================================
# 4. 提取隐状态序列
# ==================================================
def extract_hidden(agents, n_rounds=50):
    env = PrisonersDilemma3P()
    for ag in agents:
        ag.reset_hidden()
    hidden_list = [[], [], []]
    x = torch.zeros(1, 6)
    
    for t in range(n_rounds):
        actions = []
        with torch.no_grad():
            for i, ag in enumerate(agents):
                q = ag(x.clone())
                a = torch.argmax(q).item()
                actions.append(a)
                hidden_list[i].append(ag.get_hidden())
        rewards = env.step(actions)
        next_x = torch.zeros(1, 6)
        for i in range(3):
            next_x[0, i*2] = float(actions[i])
            next_x[0, i*2+1] = rewards[i] / 5.0
        x = next_x
    return [np.array(h) for h in hidden_list]

# ==================================================
# 5. 拓扑计算工具
# ==================================================
def preprocess_per_agent(hidden_list, pca_dim=PCA_DIM, smooth_win=3):
    processed_list = []
    for h in hidden_list:
        mean = np.mean(h, axis=0, keepdims=True)
        std = np.std(h, axis=0, keepdims=True) + 1e-8
        h_norm = (h - mean) / std
        pca = PCA(n_components=pca_dim)
        reduced = pca.fit_transform(h_norm)
        kernel = np.ones(smooth_win) / smooth_win
        smoothed = np.zeros_like(reduced)
        for d in range(pca_dim):
            smoothed[:, d] = np.convolve(reduced[:, d], kernel, mode='same')
        processed_list.append(smoothed)
    return processed_list, pca_dim

def time_delay_embedding(data, m=M_EMBED, tau=TAU):
    n_t, n_d = data.shape
    n_pts = n_t - (m - 1) * tau
    embedded = np.zeros((n_pts, n_d * m))
    for d in range(m):
        embedded[:, d*n_d : (d+1)*n_d] = data[d*tau : n_t - (m-1)*tau + d*tau, :]
    return embedded

def compute_alpha_b2(points_3d):
    min_val = np.min(points_3d, axis=0, keepdims=True)
    max_val = np.max(points_3d, axis=0, keepdims=True)
    points_norm = (points_3d - min_val) / (max_val - min_val + 1e-8)
    alpha = gd.AlphaComplex(points=points_norm)
    st = alpha.create_simplex_tree()
    st.compute_persistence()
    h2 = st.persistence_intervals_in_dimension(2)
    h2_f = h2[np.isfinite(h2[:, 1])]
    return np.sum(h2_f[:, 1] - h2_f[:, 0]) if len(h2_f) > 0 else 0.0

def sliding_window_b2(joint_data):
    b2_series = []
    for i in range(0, len(joint_data) - WINDOW_SIZE + 1, STEP_SIZE):
        win = joint_data[i:i+WINDOW_SIZE]
        emb = time_delay_embedding(win)
        pca3 = PCA(n_components=3)
        pts3d = pca3.fit_transform(emb)
        pts3d += np.random.normal(0, 1e-5, pts3d.shape)
        b2_series.append(compute_alpha_b2(pts3d))
    return np.array(b2_series)

# ==================================================
# 主流程：生成两组数据 + 拓扑分析 + 绘图
# ==================================================
print("=== 生成合作态（高合作偏置） ===")
agents_coop = [LSTMDQNAgent(bias_coop=2.0) for _ in range(3)]
hidden_coop = extract_hidden(agents_coop)
print(f"   合作轮占比: {np.mean([np.argmax(h, axis=1) for h in hidden_coop]==0):.2%}")

print("\n=== 训练背叛态（强化学习收敛） ===")
agents_defect, coop_rates = train_agents()
hidden_defect = extract_hidden(agents_defect)
print(f"   最终合作率: {coop_rates[-1]:.2%}")

print("\n=== 拓扑计算 ===")
proc_coop, dim_per_agent = preprocess_per_agent(hidden_coop)
proc_defect, _ = preprocess_per_agent(hidden_defect)

joint_coop = np.hstack(proc_coop)
joint_defect = np.hstack(proc_defect)

b2_coop = sliding_window_b2(joint_coop)
b2_defect = sliding_window_b2(joint_defect)

print(f"合作态 β2 均值: {np.mean(b2_coop):.4f}")
print(f"背叛态 β2 均值: {np.mean(b2_defect):.4f}")

# 置换检验
n_perm = 1000
real_diff = np.mean(b2_defect) - np.mean(b2_coop)
pool = np.concatenate([b2_coop, b2_defect])
n_c = len(b2_coop)
perm_diffs = np.zeros(n_perm)
for i in range(n_perm):
    perm = np.random.permutation(pool)
    perm_diffs[i] = np.mean(perm[n_c:]) - np.mean(perm[:n_c])
p_val = (np.sum(perm_diffs >= real_diff) + 1) / (n_perm + 1)
print(f"置换检验 p = {p_val:.4f}")

# 不可还原性
def calc_avg_b2(h_list):
    proc, _ = preprocess_per_agent(h_list)
    joint = np.hstack(proc)
    b2 = sliding_window_b2(joint)
    return np.mean(b2)

b2_single_sum = sum(calc_avg_b2([h]) for h in hidden_defect)
b2_pair_sum = calc_avg_b2([hidden_defect[0], hidden_defect[1]]) + \
              calc_avg_b2([hidden_defect[1], hidden_defect[2]]) + \
              calc_avg_b2([hidden_defect[0], hidden_defect[2]])
b2_joint = calc_avg_b2(hidden_defect)

print(f"\n不可还原性检验:")
print(f"  单主体之和: {b2_single_sum:.4f}")
print(f"  双主体之和: {b2_pair_sum:.4f}")
print(f"  三主体整体: {b2_joint:.4f}")

# ==================================================
# 绘图：三张子图总结
# ==================================================
print("\n📊 生成总结图...")
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 左图：状态差异
ax1 = axes[0]
ax1.plot(b2_coop, label='Cooperation', color='#3182bd', linewidth=1.5)
ax1.plot(b2_defect, label='Defection (trained)', color='#d9534f', linewidth=1.5)
ax1.set_xlabel('Time Window', fontsize=10)
ax1.set_ylabel('β₂ total lifetime', fontsize=10)
ax1.set_title('State Difference', fontsize=12, pad=10)
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.2, linestyle='--')

# 中图：置换检验
ax2 = axes[1]
ax2.hist(perm_diffs, bins=40, color='#cccccc', edgecolor='white', alpha=0.8, label='Null distribution')
ax2.axvline(real_diff, color='#d9534f', linewidth=2.5, label='True effect')
ax2.text(real_diff*1.03, ax2.get_ylim()[1]*0.78,
         f'p = {p_val:.3f}\nN = 1000', color='#d9534f', fontsize=10)
ax2.set_xlabel('β₂ difference (Defect − Coop)', fontsize=10)
ax2.set_ylabel('Frequency', fontsize=10)
ax2.set_title('Permutation Test', fontsize=12, pad=10)
ax2.legend(frameon=False, fontsize=9, loc='upper left')
ax2.grid(axis='y', alpha=0.2, linestyle='--')

# 右图：不可还原性
ax3 = axes[2]
levels = ['Single\n(sum)', 'Pair\n(sum)', 'Joint\n(3-agent)']
values = [b2_single_sum, b2_pair_sum, b2_joint]
colors = ['#9ecae1', '#6baed6', '#3182bd']
ax3.bar(levels, values, color=colors, alpha=0.85, width=0.6)
ax3.set_ylabel('β₂ total lifetime', fontsize=10)
ax3.set_title('Irreducibility Across Levels', fontsize=12, pad=10)
ax3.grid(axis='y', alpha=0.2, linestyle='--')

plt.suptitle('Trained LSTM Multi-Agent Higher-Order Topology (PRDBE-V9)', fontsize=13, y=1.02)
plt.tight_layout()

save_path = "/Users/zhanglei/Desktop/V9_lstm_trained_summary.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"✅ LSTM训练版总结图已保存: {save_path}")
plt.close()
