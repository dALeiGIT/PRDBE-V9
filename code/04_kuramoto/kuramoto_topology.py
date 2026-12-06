import os
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
import gudhi as gd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 参数
# ==================================================
N_OSCILLATORS = 3
TOTAL_STEPS = 100
DT = 0.01

# 耦合强度：低耦合=失同步（摩擦/背叛）；高耦合=同步（共染/合作）
K_LOW = 0.1    # 失同步态
K_HIGH = 2.0   # 同步态

PCA_DIM = 5
M_EMBED = 5
TAU = 2
WINDOW_SIZE = 30
STEP_SIZE = 4
SEED = 42
np.random.seed(SEED)

# ==================================================
# 1. Kuramoto 耦合振子动力学
# ==================================================
def kuramoto_dynamics(n_osc, K, total_steps, dt):
    """
    最简Kuramoto模型：n个相位振子，耦合强度K
    返回：每个振子的时序特征 (时间步 × 振子数 × 特征维)
    """
    # 随机固有频率
    omega = np.random.normal(loc=1.0, scale=0.2, size=n_osc)
    # 随机初始相位
    theta = np.random.uniform(0, 2*np.pi, size=n_osc)
    
    theta_hist = np.zeros((total_steps, n_osc))
    
    for t in range(total_steps):
        theta_hist[t] = theta
        # 计算耦合项
        mean_cos = np.mean(np.cos(theta))
        mean_sin = np.mean(np.sin(theta))
        order_param = np.arctan2(mean_sin, mean_cos)
        
        # 相位更新
        dtheta = omega + K * np.sin(order_param - theta)
        theta = theta + dtheta * dt
        theta = theta % (2 * np.pi)
    
    # 构造每个振子的高维特征（相位、瞬时频率、一阶差分、二阶差分）
    feat_list = []
    for i in range(n_osc):
        phase = theta_hist[:, i:i+1]
        freq = np.gradient(phase[:, 0])[:, None]
        acc = np.gradient(freq[:, 0])[:, None]
        cos_feat = np.cos(phase)
        sin_feat = np.sin(phase)
        feat = np.hstack([phase, freq, acc, cos_feat, sin_feat])
        feat_list.append(feat)
    
    return feat_list

print("🌊 生成低耦合失同步态（摩擦/背叛）...")
feat_defect = kuramoto_dynamics(N_OSCILLATORS, K_LOW, TOTAL_STEPS, DT)
print("🌊 生成高耦合同步态（共染/合作）...")
feat_coop = kuramoto_dynamics(N_OSCILLATORS, K_HIGH, TOTAL_STEPS, DT)

# ==================================================
# 2. 拓扑计算工具（与前三套系统100%一致）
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
# 3. 核心拓扑分析
# ==================================================
print("\n🧮 拓扑计算中...")
proc_coop, dim_per_agent = preprocess_per_agent(feat_coop)
proc_defect, _ = preprocess_per_agent(feat_defect)

joint_coop = np.hstack(proc_coop)
joint_defect = np.hstack(proc_defect)

b2_coop = sliding_window_b2(joint_coop)
b2_defect = sliding_window_b2(joint_defect)

print(f"   同步(合作)态 β2 均值: {np.mean(b2_coop):.4f}")
print(f"   失步(背叛)态 β2 均值: {np.mean(b2_defect):.4f}")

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

# 不可还原性
def calc_avg_b2(feat_list):
    proc, _ = preprocess_per_agent(feat_list)
    joint = np.hstack(proc)
    b2 = sliding_window_b2(joint)
    return np.mean(b2)

b2_single_sum = sum(calc_avg_b2([f]) for f in feat_defect)
b2_pair_sum = calc_avg_b2([feat_defect[0], feat_defect[1]]) + \
              calc_avg_b2([feat_defect[1], feat_defect[2]]) + \
              calc_avg_b2([feat_defect[0], feat_defect[2]])
b2_joint = calc_avg_b2(feat_defect)

print(f"\n不可还原性检验:")
print(f"  单主体之和: {b2_single_sum:.4f}")
print(f"  双主体之和: {b2_pair_sum:.4f}")
print(f"  三主体整体: {b2_joint:.4f}")

# ==================================================
# 4. 绘图（与前三套系统风格完全统一）
# ==================================================
print("\n📊 生成结果图...")
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 左：状态差异
ax1 = axes[0]
ax1.plot(b2_coop, label='Synchronized (Coop-like)', color='#3182bd', linewidth=1.5)
ax1.plot(b2_defect, label='Desynchronized (Defect-like)', color='#d9534f', linewidth=1.5)
ax1.set_xlabel('Time Window', fontsize=10)
ax1.set_ylabel('β₂ total lifetime', fontsize=10)
ax1.set_title('State Difference', fontsize=12, pad=10)
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.2, linestyle='--')

# 中图：置换检验（修复版）
ax2 = axes[1]
ax2.hist(perm_diffs, bins=40, color='#cccccc', edgecolor='white', alpha=0.8, label='Null distribution')
ax2.axvline(real_diff, color='#d9534f', linewidth=2.5, label='True effect')

# 修复：文字自动放到红线右侧，不重叠
x_range = ax2.get_xlim()[1] - ax2.get_xlim()[0]
text_x = real_diff + x_range * 0.03
ax2.text(text_x, ax2.get_ylim()[1]*0.78,
         f'p = {p_val:.3f}\nN = 1000', color='#d9534f', fontsize=10, va='top')

ax2.set_xlabel('β₂ difference (Desync − Sync)', fontsize=10)
ax2.set_ylabel('Frequency', fontsize=10)
ax2.set_title('Permutation Test', fontsize=12, pad=10)
ax2.legend(frameon=False, fontsize=9, loc='upper left')
ax2.grid(axis='y', alpha=0.2, linestyle='--')

# 右：不可还原性
ax3 = axes[2]
levels = ['Single\n(sum)', 'Pair\n(sum)', 'Joint\n(3-osc)']
values = [b2_single_sum, b2_pair_sum, b2_joint]
colors = ['#9ecae1', '#6baed6', '#3182bd']
ax3.bar(levels, values, color=colors, alpha=0.85, width=0.6)
ax3.set_ylabel('β₂ total lifetime', fontsize=10)
ax3.set_title('Irreducibility Across Levels', fontsize=12, pad=10)
ax3.grid(axis='y', alpha=0.2, linestyle='--')

plt.suptitle('Kuramoto Coupled Oscillators Higher-Order Topology (PRDBE-V9)', fontsize=13, y=1.02)
plt.tight_layout()

save_path = "/Users/zhanglei/Desktop/V9_kuramoto_topology.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"✅ Kuramoto拓扑图已保存: {save_path}")
plt.close()
