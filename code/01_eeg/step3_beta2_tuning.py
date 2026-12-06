import mne
import numpy as np
import gudhi as gd
import glob
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 1. 载入数据
print("🔍 正在载入 G01 数据...")
all_set_files = glob.glob("/Users/zhanglei/Desktop/**/*.set", recursive=True)
g01_files = sorted([f for f in all_set_files if 'G01' in f and 'pdfeedback' in f])
epochs1 = mne.io.read_epochs_eeglab(g01_files[0], verbose=False)
epochs2 = mne.io.read_epochs_eeglab(g01_files[1], verbose=False)
epochs3 = mne.io.read_epochs_eeglab(g01_files[2], verbose=False)

trial_1 = epochs1.get_data()[0]
trial_2 = epochs2.get_data()[0]
trial_3 = epochs3.get_data()[0]

# 2. 核心计算（只用 Rips，扫描阈值）
def compute_topology(joint_data, max_edge):
    corr = np.corrcoef(joint_data)
    dist = 1 - np.abs(corr)
    np.fill_diagonal(dist, 0)
    
    # 统一使用 Rips 复形
    simplicial = gd.RipsComplex(distance_matrix=dist, max_edge_length=max_edge)
    st = simplicial.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    diag_h1 = st.persistence_intervals_in_dimension(1)
    diag_h2 = st.persistence_intervals_in_dimension(2)
    
    # 计算寿命和（剔除无限大）
    b1 = np.sum(diag_h1[np.isfinite(diag_h1[:, 1]), 1] - diag_h1[np.isfinite(diag_h1[:, 1]), 0]) if len(diag_h1) > 0 else 0.0
    b2 = np.sum(diag_h2[np.isfinite(diag_h2[:, 1]), 1] - diag_h2[np.isfinite(diag_h2[:, 1]), 0]) if len(diag_h2) > 0 else 0.0
    
    return b1, b2

# 3. 参数扫描
window_size = 100
step_size = 20
i = 10 # 测试第 10 个滑动窗口

joint_window = np.vstack([
    trial_1[:, i:i+window_size],
    trial_2[:, i:i+window_size],
    trial_3[:, i:i+window_size]
])

print(f"\n🧪 开始 Rips 复形阈值扫描 (测试窗口 {i})...")
# 降低阈值，让它变得极其稀疏！
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

for thresh in thresholds:
    b1, b2 = compute_topology(joint_window, max_edge=thresh)
    print(f"阈值 max_edge = {thresh:.1f} | β1寿命 = {b1:.3f} | β2寿命 = {b2:.3f}")

# 4. 画相关性热力图
plt.figure(figsize=(8, 6))
corr_matrix = np.corrcoef(joint_window)
im = plt.imshow(np.abs(corr_matrix), cmap='viridis', vmin=0, vmax=1)
plt.colorbar(im, label='Absolute Correlation')
plt.title('Multi-brain Cross-Correlation (Window 10)')
plt.xlabel('Nodes (A19 + B19 + C19)')
plt.ylabel('Nodes (A19 + B19 + C19)')
plt.show()