import mne
import numpy as np
import gudhi as gd
import glob
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 1. 加载三脑EEG数据
# ==================================================
print("🔍 正在载入 G01 组三脑EEG数据...")
all_set_files = glob.glob("/Users/zhanglei/Desktop/**/*.set", recursive=True)
g01_files = sorted([f for f in all_set_files if 'G01' in f and 'pdfeedback' in f])

epochs1 = mne.io.read_epochs_eeglab(g01_files[0], verbose=False)
epochs2 = mne.io.read_epochs_eeglab(g01_files[1], verbose=False)
epochs3 = mne.io.read_epochs_eeglab(g01_files[2], verbose=False)

n_trials = len(epochs1)
print(f"   总试次数: {n_trials}")

# ==================================================
# 2. 行为事件分组
# ==================================================
print("\n📋 正在读取行为事件文件...")
event_files = glob.glob("/Users/zhanglei/Desktop/**/*G01*_events.tsv", recursive=True)
events_df = pd.read_csv(event_files[0], sep='\t')

COOP_OUTCOMES = ['coop']
DEFECT_OUTCOMES = ['def']

coop_idx = events_df[events_df['triad_outcome'].str.lower().isin(COOP_OUTCOMES)].index.tolist()
defect_idx = events_df[events_df['triad_outcome'].str.lower().isin(DEFECT_OUTCOMES)].index.tolist()

print(f"   合作组: {len(coop_idx)} 试次")
print(f"   背叛组: {len(defect_idx)} 试次")

# ==================================================
# 3. 单试次 β2 计算（Alpha Complex 核心逻辑）
# ==================================================
def time_delay_embedding(data, m=3, tau=3):
    channels, timepoints = data.shape
    num_points = timepoints - (m - 1) * tau
    embedded = []
    for i in range(num_points):
        point = np.concatenate([data[:, i + j * tau] for j in range(m)])
        embedded.append(point)
    return np.array(embedded)

def compute_single_trial_beta2(trial_a, trial_b, trial_c, m=3, tau=3, window_size=300):
    try:
        joint = np.vstack([trial_a, trial_b, trial_c])
        win_data = joint[:, :window_size]
        win_data = (win_data - win_data.mean(axis=1, keepdims=True)) / win_data.std(axis=1, keepdims=True)
        
        points = time_delay_embedding(win_data, m=m, tau=tau)
        pca = PCA(n_components=3)
        points_3d = pca.fit_transform(points)
        
        alpha = gd.AlphaComplex(points=points_3d)
        st = alpha.create_simplex_tree()
        st.compute_persistence()
        
        h2 = st.persistence_intervals_in_dimension(2)
        finite_h2 = h2[np.isfinite(h2[:, 1])]
        num_beta2 = len(finite_h2)
        life_beta2 = np.sum(finite_h2[:, 1] - finite_h2[:, 0]) if num_beta2 > 0 else 0.0
        
        return num_beta2, life_beta2
    except:
        return np.nan, np.nan

# ==================================================
# 4. 全试次批量计算
# ==================================================
print("\n⚙️  开始批量计算所有试次的 β2 ...")
all_num_beta2 = np.zeros(n_trials)
all_life_beta2 = np.zeros(n_trials)

for i in range(n_trials):
    t1 = epochs1.get_data()[i]
    t2 = epochs2.get_data()[i]
    t3 = epochs3.get_data()[i]
    num, life = compute_single_trial_beta2(t1, t2, t3)
    all_num_beta2[i] = num
    all_life_beta2[i] = life
    if (i+1) % 10 == 0:
        print(f"   已完成 {i+1}/{n_trials} 试次")

print("   ✅ 全试次计算完成")

# ==================================================
# 5. 置换检验（1000次，固定种子可复现）
# ==================================================
def permutation_test(group_a, group_b, n_perm=1000, seed=42):
    """
    双侧置换检验
    返回: 真实组间差值、p值、置换分布
    """
    np.random.seed(seed)
    real_diff = np.mean(group_b) - np.mean(group_a)
    all_vals = np.concatenate([group_a, group_b])
    n_a = len(group_a)
    perm_diffs = np.zeros(n_perm)
    
    for i in range(n_perm):
        permuted = np.random.permutation(all_vals)
        perm_diffs[i] = np.mean(permuted[n_a:]) - np.mean(permuted[:n_a])
    
    # 双侧p值
    p_value = np.sum(np.abs(perm_diffs) >= np.abs(real_diff)) / n_perm
    return real_diff, p_value, perm_diffs

# 提取两组数据
coop_num = all_num_beta2[coop_idx]
defect_num = all_num_beta2[defect_idx]
coop_life = all_life_beta2[coop_idx]
defect_life = all_life_beta2[defect_idx]

print("\n" + "="*60)
print("📊 === 置换检验结果 (1000 permutations) ===")
print("="*60)

# β2 数量
diff_num, p_num, _ = permutation_test(coop_num, defect_num)
print(f"\n【β2 空洞数量】")
print(f"  合作组: 均值 = {np.mean(coop_num):.2f} ± {np.std(coop_num):.2f}")
print(f"  背叛组: 均值 = {np.mean(defect_num):.2f} ± {np.std(defect_num):.2f}")
print(f"  组间差值 (背叛-合作) = {diff_num:.2f}")
print(f"  置换检验 p = {p_num:.4f}")
print(f"  显著性: {'✅ p < 0.05' if p_num < 0.05 else '❌ p ≥ 0.05'}")

# β2 寿命
diff_life, p_life, _ = permutation_test(coop_life, defect_life)
print(f"\n【β2 总寿命】")
print(f"  合作组: 均值 = {np.mean(coop_life):.4f} ± {np.std(coop_life):.4f}")
print(f"  背叛组: 均值 = {np.mean(defect_life):.4f} ± {np.std(defect_life):.4f}")
print(f"  置换检验 p = {p_life:.4f}")

print("\n" + "="*60)

# ==================================================
# 6. 绘制核心结果图并保存到桌面
# ==================================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, ax = plt.subplots(figsize=(5, 6))

# 箱线图
box_data = [coop_num, defect_num]
box = ax.boxplot(box_data, patch_artist=True, widths=0.5,
                 medianprops={'color': 'black', 'linewidth': 1.2},
                 whiskerprops={'color': 'black', 'linewidth': 0.8},
                 capprops={'color': 'black', 'linewidth': 0.8})

# 箱体配色
colors = ['#73a9cf', '#d96459']
for patch, color in zip(box['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

# 叠加散点
x_pos = [1, 2]
for x, data in zip(x_pos, box_data):
    x_jitter = np.random.normal(x, 0.04, size=len(data))
    ax.scatter(x_jitter, data, color='#333333', s=12, alpha=0.6, zorder=3)

# 标注显著性
y_max = max(np.max(coop_num), np.max(defect_num))
h = y_max * 0.08
y_anno = y_max + h
ax.plot([1, 1, 2, 2], [y_anno, y_anno+h, y_anno+h, y_anno],
        color='black', linewidth=0.8)
ax.text(1.5, y_anno + h*1.2, f'p = {p_num:.3f}',
        ha='center', va='bottom', fontsize=10)

# 坐标轴与标题
ax.set_xticks(x_pos)
ax.set_xticklabels(['Cooperation', 'Defection'], fontsize=11)
ax.set_ylabel('Number of 2D Cavities (β₂ count)', fontsize=11)
ax.set_title('Multi-brain Higher-Order Topology\nPRDBE-V9 Pilot Result', fontsize=12, pad=15)
ax.grid(axis='y', alpha=0.2, linestyle='--')
ax.set_ylim(bottom=0)

plt.tight_layout()

# 保存到桌面
save_path = "/Users/zhanglei/Desktop/V9_beta2_core_result.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"\n🖼️  核心结果图已保存至桌面: {save_path}")
plt.close()
