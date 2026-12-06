import mne
import numpy as np
import gudhi as gd
import os
import glob
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore') # 屏蔽刚才那个烦人的头围警告

# ==========================================
# 1. 自动加载数据 (和刚才一样)
# ==========================================
print("🔍 正在载入三脑数据...")
all_set_files = glob.glob("/Users/zhanglei/Desktop/**/*.set", recursive=True)
g01_files = sorted([f for f in all_set_files if 'G01' in f and 'pdfeedback' in f])

epochs1 = mne.io.read_epochs_eeglab(g01_files[0], verbose=False)
epochs2 = mne.io.read_epochs_eeglab(g01_files[1], verbose=False)
epochs3 = mne.io.read_epochs_eeglab(g01_files[2], verbose=False)

# 我们取第一个试次 (Trial 0) 来跑测试
trial_1 = epochs1.get_data()[0]
trial_2 = epochs2.get_data()[0]
trial_3 = epochs3.get_data()[0]

# ==========================================
# 2. 核心计算函数
# ==========================================
def compute_topology(joint_data, max_dim=2):
    """计算联合点云的持久同调，返回 β1, β2 的总寿命"""
    # 皮尔逊相关系数矩阵
    corr = np.corrcoef(joint_data)
    dist = 1 - np.abs(corr)
    np.fill_diagonal(dist, 0)
    
    # 构建 Rips 复形 (截断距离设为 0.8)
    rips = gd.RipsComplex(distance_matrix=dist, max_edge_length=0.8)
    st = rips.create_simplex_tree(max_dimension=max_dim)
    st.compute_persistence()
    
    # 提取 β1 (一维环)
    diag_h1 = st.persistence_intervals_in_dimension(1)
    b1_life = 0.0
    if len(diag_h1) > 0:
        finite_h1 = diag_h1[np.isfinite(diag_h1[:, 1])]
        if len(finite_h1) > 0:
            b1_life = np.sum(finite_h1[:, 1] - finite_h1[:, 0])
            
    # 提取 β2 (二维空洞/面)
    b2_life = 0.0
    if max_dim >= 2:
        diag_h2 = st.persistence_intervals_in_dimension(2)
        if len(diag_h2) > 0:
            finite_h2 = diag_h2[np.isfinite(diag_h2[:, 1])]
            if len(finite_h2) > 0:
                b2_life = np.sum(finite_h2[:, 1] - finite_h2[:, 0])
                
    return b1_life, b2_life

# ==========================================
# 3. 滑动窗口计算
# ==========================================
window_size = 100
step_size = 20

beta1_series = []
beta2_series = []

print("⏳ 正在计算高阶拓扑 (β1 和 β2)...")
for i in range(0, trial_1.shape[1] - window_size, step_size):
    # 拼接三个人的数据
    joint_window = np.vstack([
        trial_1[:, i:i+window_size],
        trial_2[:, i:i+window_size],
        trial_3[:, i:i+window_size]
    ])
    
    b1, b2 = compute_topology(joint_window, max_dim=2)
    beta1_series.append(b1)
    beta2_series.append(b2)

# ==========================================
# 4. 可视化输出
# ==========================================
print("✅ 计算完成！")
print(f"β1 序列: {[round(x, 3) for x in beta1_series]}")
print(f"β2 序列: {[round(x, 3) for x in beta2_series]}")

plt.figure(figsize=(10, 4))
plt.plot(beta1_series, label='β₁ (1D loops)', color='blue', marker='o')
plt.plot(beta2_series, label='β₂ (2D cavities)', color='red', marker='s')
plt.title('Multi-brain Topological Evolution (Trial 0)')
plt.xlabel('Time Windows')
plt.ylabel('Total Lifetime')
plt.legend()
plt.grid(alpha=0.3)
plt.show()