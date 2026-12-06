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
    def __init__(self, input_dim=6, hidden_dim=32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)
        self.optimizer = optim.Adam(self.parameters(), lr=LR)
        self.criterion = nn.MSELoss()
        self.h = None
    
    def reset_hidden(self):
        self.h = None
    
    def forward(self, x):
        # 关键修复：隐状态detach，切断历史梯度链
        if self.h is not None:
            self.h = (self.h[0].detach(), self.h[1].detach())
        out, self.h = self.lstm(x.unsqueeze(0), self.h)
        q_values = self.fc(out.squeeze(0))
        return q_values.squeeze()
    
    def get_hidden(self):
        return self.h[0].squeeze().detach().numpy()

# ==================================================
# 3. 修复后训练流程（无计算图冲突）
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
            # ---------- 第一步：选动作（不保留梯度） ----------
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

            # ---------- 第二步：逐个训练（独立前向+独立反向） ----------
            for i in range(3):
                ag = agents[i]
                # 重新前向计算，构建独立计算图
                q_train = ag(x.clone())
                with torch.no_grad():
                    max_next_q = torch.max(q_train)
                    target = rewards[i] + GAMMA * max_next_q
                current_q = q_train[actions[i]]
                loss = ag.criterion(current_q, target)

                ag.optimizer.zero_grad()
                loss.backward()
                ag.optimizer.step()

            # 下一时刻输入
            next_x = torch.zeros(1, 6)
            for i in range(3):
                next_x[0, i*2] = float(actions[i])
                next_x[0, i*2+1] = rewards[i] / 5.0
            x = next_x

        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        coop_rate = np.mean(np.array(ep_actions) == 0)
        coop_rates.append(coop_rate)
        
        if (ep+1) % 50 == 0:
            print(f"   第 {ep+1} 轮，合作率: {coop_rate:.2%}, epsilon: {epsilon:.3f}")

    return agents, coop_rates

print("🎮 开始训练智能体组...")
agents_trained, coop_rates = train_agents()
print(f"✅ 训练完成，最终合作率: {coop_rates[-1]:.2%}")

# ==================================================
# 4. 提取收敛后的隐状态序列
# ==================================================
def extract_hidden_sequence(agents, n_rounds=50):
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

print("\n📥 提取训练后隐状态序列...")
hidden_trained = extract_hidden_sequence(agents_trained)

# ==================================================
# 5. 拓扑计算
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

def compute_alpha_betti(points_3d):
    min_val = np.min(points_3d, axis=0, keepdims=True)
    max_val = np.max(points_3d, axis=0, keepdims=True)
    points_norm = (points_3d - min_val) / (max_val - min_val + 1e-8)
    alpha = gd.AlphaComplex(points=points_norm)
    st = alpha.create_simplex_tree()
    st.compute_persistence()
    h2 = st.persistence_intervals_in_dimension(2)
    h2_f = h2[np.isfinite(h2[:, 1])]
    b2 = np.sum(h2_f[:, 1] - h2_f[:, 0]) if len(h2_f) > 0 else 0.0
    return b2

def sliding_window_b2(joint_data):
    b2_series = []
    for i in range(0, len(joint_data) - WINDOW_SIZE + 1, STEP_SIZE):
        win = joint_data[i:i+WINDOW_SIZE]
        emb = time_delay_embedding(win)
        pca3 = PCA(n_components=3)
        pts3d = pca3.fit_transform(emb)
        pts3d += np.random.normal(0, 1e-5, pts3d.shape)
        b2 = compute_alpha_betti(pts3d)
        b2_series.append(b2)
    return np.array(b2_series)

print("\n🧮 拓扑计算中...")
proc_trained, dim_per_agent = preprocess_per_agent(hidden_trained)
joint_trained = np.hstack(proc_trained)
b2_trained = sliding_window_b2(joint_trained)
print(f"   训练收敛态 β2 均值: {np.mean(b2_trained):.4f}")

# ==================================================
# 6. 绘图
# ==================================================
print("\n📊 生成结果图...")
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

ax1.plot(coop_rates, color='#3182bd', linewidth=1.5)
ax1.set_xlabel('Training Episode')
ax1.set_ylabel('Cooperation Rate')
ax1.set_title('Training Convergence: Cooperation Rate')
ax1.grid(alpha=0.2, linestyle='--')

ax2.plot(b2_trained, color='#d9534f', linewidth=1.5)
ax2.set_xlabel('Time Window')
ax2.set_ylabel('β₂ total lifetime')
ax2.set_title('β₂ Evolution After Convergence')
ax2.grid(alpha=0.2, linestyle='--')

plt.suptitle('Trained LSTM Multi-Agent Topology (PRDBE-V9)', y=1.02)
plt.tight_layout()

save_path = "/Users/zhanglei/Desktop/V9_lstm_trained_final.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"✅ 训练版LSTM拓扑图已保存: {save_path}")
plt.close()
