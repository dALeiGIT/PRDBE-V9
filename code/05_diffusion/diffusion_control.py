import numpy as np
import gudhi as gd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 参数
# ==================================================
DIFFUSION_STEPS = 50
NOISE_STD = 0.05
COUPLING_STRENGTH = 0.02
PCA_DIM = 5
M_EMBED = 5
TAU = 2
WINDOW_SIZE = 20
STEP_SIZE = 4
SEED = 42
np.random.seed(SEED)

# ==================================================
# 1. 多主体扩散过程
# ==================================================
def multi_agent_diffusion(mode='cooperation'):
    """
    mode: cooperation=粒子间吸引；defection=粒子间排斥
    返回：3个粒子的时序状态 (steps × 3粒子)
    """
    # 初始三个粒子随机位置
    x = np.random.randn(3) * 0.5
    trajectory = np.zeros((DIFFUSION_STEPS, 3))
    
    for t in range(DIFFUSION_STEPS):
        trajectory[t] = x
        
        # 相互作用力
        force = np.zeros(3)
        for i in range(3):
            for j in range(3):
                if i == j: continue
                diff = x[j] - x[i]
                if mode == 'cooperation':
                    force[i] += COUPLING_STRENGTH * diff  # 吸引
                else:
                    force[i] -= COUPLING_STRENGTH * diff  # 排斥
        
        # 去噪步 + 噪声
        x = x + force + np.random.randn(3) * NOISE_STD
    
    # 构造高维隐状态：每个粒子扩展成特征向量
    hidden = np.zeros((DIFFUSION_STEPS, 3*8))
    for i in range(3):
        # 每个粒子构造8维特征：位置、速度、加速度、历史均值
        pos = trajectory[:, i]
        vel = np.gradient(pos)
        acc = np.gradient(vel)
        mean = np.convolve(pos, np.ones(5)/5, mode='same')
        hidden[:, i*8:i*8+1] = pos[:, None]
        hidden[:, i*8:i*8+2] = vel[:, None]
        hidden[:, i*8:i*8+3] = acc[:, None]
        hidden[:, i*8:i*8+4] = mean[:, None]
        hidden[:, i*8+4:i*8+8] = pos[:, None] * np.array([[1,2,3,4]])
    
    # 拆分为三个主体的隐状态列表
    hidden_list = [hidden[:, i*8:(i+1)*8] for i in range(3)]
    return hidden_list

print("🌊 生成合作态扩散序列...")
hidden_coop = multi_agent_diffusion('cooperation')
print("🌊 生成背叛态扩散序列...")
hidden_defect = multi_agent_diffusion('defection')

# ==================================================
# 2. 拓扑计算（和之前管线完全一致）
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
proc_coop, dim_per_agent = preprocess_per_agent(hidden_coop)
proc_defect, _ = preprocess_per_agent(hidden_defect)

joint_coop = np.hstack(proc_coop)
joint_defect = np.hstack(proc_defect)

b2_coop = sliding_window_b2(joint_coop)
b2_defect = sliding_window_b2(joint_defect)

print(f"   合作态 β2 均值: {np.mean(b2_coop):.4f}")
print(f"   背叛态 β2 均值: {np.mean(b2_defect):.4f}")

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
print(f"   置换检验 p = {p_val:.4f}")

# ==================================================
# 3. 绘图
# ==================================================
print("\n📊 生成结果图...")
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

ax1 = axes[0]
ax1.plot(b2_coop, label='Cooperation', color='#3182bd', lw=1.5)
ax1.plot(b2_defect, label='Defection', color='#d9534f', lw=1.5)
ax1.set_xlabel('Diffusion Step')
ax1.set_ylabel('β₂ total lifetime')
ax1.set_title('State Difference (Diffusion Model)')
ax1.legend(frameon=False)
ax1.grid(alpha=0.2, ls='--')

ax2 = axes[1]
ax2.hist(perm_diffs, bins=40, color='#cccccc', edgecolor='white', alpha=0.8, label='Null distribution')
ax2.axvline(real_diff, color='#d9534f', lw=2.5, label='True effect')
ax2.text(real_diff*1.03, ax2.get_ylim()[1]*0.78, f'p = {p_val:.3f}\nN=1000', color='#d9534f', fontsize=10)
ax2.set_xlabel('β₂ difference (Defect - Coop)')
ax2.set_ylabel('Frequency')
ax2.set_title('Permutation Test')
ax2.legend(frameon=False)
ax2.grid(axis='y', alpha=0.2, ls='--')

plt.suptitle('Diffusion Model Multi-Agent Topology (PRDBE-V9)', y=1.02)
plt.tight_layout()
save_path = "/Users/zhanglei/Desktop/V9_diffusion_topology.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"✅ 扩散模型拓扑图已保存: {save_path}")
plt.close()
