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
# 1. 自动发现所有三人组数据
# ==================================================
print("🔍 正在扫描所有三人组数据...")
data_dir = "/Users/zhanglei/Desktop/Multi-brain experimental data"
all_set_files = glob.glob(f"{data_dir}/*_task-pdfeedback_eeg.set")

group_ids = sorted(list(set([f.split('sub-')[1][:3] for f in all_set_files])))
print(f"   发现 {len(group_ids)} 个三人组: {group_ids}")

# ==================================================
# 2. 核心计算函数（Alpha Complex 逻辑不变）
# ==================================================
def time_delay_embedding(data, m=3, tau=3):
    channels, timepoints = data.shape
    num_points = timepoints - (m - 1) * tau
    embedded = []
    for i in range(num_points):
        point = np.concatenate([data[:, i + j * tau] for j in range(m)])
        embedded.append(point)
    return np.array(embedded)

def compute_beta2_count(*trial_data_list, m=3, tau=3, window_size=300):
    try:
        joint = np.vstack(trial_data_list)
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
        return len(finite_h2)
    except:
        return np.nan

# ==================================================
# 3. 置换检验函数
# ==================================================
def permutation_test(group_a, group_b, n_perm=1000, seed=42):
    np.random.seed(seed)
    real_diff = np.mean(group_b) - np.mean(group_a)
    all_vals = np.concatenate([group_a, group_b])
    n_a = len(group_a)
    perm_diffs = np.zeros(n_perm)
    
    for i in range(n_perm):
        permuted = np.random.permutation(all_vals)
        perm_diffs[i] = np.mean(permuted[n_a:]) - np.mean(permuted[:n_a])
    
    p_value = np.sum(np.abs(perm_diffs) >= np.abs(real_diff)) / n_perm
    return real_diff, p_value

# ==================================================
# 4. 批量计算所有组的单脑/双脑/三脑 β2
# ==================================================
all_results = []

for group in group_ids:
    print(f"\n⚙️  正在处理 {group} 组...")
    
    files = sorted([f for f in all_set_files if group in f])
    epochs_list = [mne.io.read_epochs_eeglab(f, verbose=False) for f in files]
    n_trials = len(epochs_list[0])
    
    event_file = glob.glob(f"{data_dir}/sub-{group}S*_task-pddecision_events.tsv")[0]
    events = pd.read_csv(event_file, sep='\t')
    coop_idx = events[events['triad_outcome'].str.lower() == 'coop'].index.tolist()
    defect_idx = events[events['triad_outcome'].str.lower() == 'def'].index.tolist()
    
    for i in range(n_trials):
        t1 = epochs_list[0].get_data()[i]
        t2 = epochs_list[1].get_data()[i]
        t3 = epochs_list[2].get_data()[i]
        
        b2_s1 = compute_beta2_count(t1)
        b2_s2 = compute_beta2_count(t2)
        b2_s3 = compute_beta2_count(t3)
        single_sum = b2_s1 + b2_s2 + b2_s3
        
        b2_ab = compute_beta2_count(t1, t2)
        b2_bc = compute_beta2_count(t2, t3)
        b2_ac = compute_beta2_count(t1, t3)
        pair_sum = b2_ab + b2_bc + b2_ac
        
        joint = compute_beta2_count(t1, t2, t3)
        
        condition = 'coop' if i in coop_idx else 'defect'
        all_results.append({
            'group': group,
            'trial': i,
            'condition': condition,
            'single_sum': single_sum,
            'pair_sum': pair_sum,
            'joint': joint,
            'emergence_delta': joint - pair_sum
        })
    
    print(f"   {group} 组计算完成")

df = pd.DataFrame(all_results)
print("\n✅ 所有组计算完成")

# ==================================================
# 5. 统计检验
# ==================================================
coop_df = df[df['condition'] == 'coop']
defect_df = df[df['condition'] == 'defect']

_, p_joint = permutation_test(coop_df['joint'].values, defect_df['joint'].values)

# ==================================================
# 6. 最终版绘图（修正布局与显示）
# ==================================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5), gridspec_kw={'width_ratios': [1, 1.2]})

# ========== 左图：不可还原性层级对比 ==========
levels = ['Single\n(sum)', 'Pair\n(sum)', 'Joint\n(3-brain)']
means = [df['single_sum'].mean(), df['pair_sum'].mean(), df['joint'].mean()]
stds = [df['single_sum'].std(), df['pair_sum'].std(), df['joint'].std()]

bars = ax1.bar(levels, means, yerr=stds, capsize=4, 
               color=['#9ecae1', '#6baed6', '#3182bd'], alpha=0.8, width=0.6)

ax1.set_ylabel('β₂ cavity count', fontsize=11)
ax1.set_title('Irreducibility of Higher-Order Topology', fontsize=12, pad=12)
ax1.grid(axis='y', alpha=0.2, linestyle='--')

# 涌现增量标注
ax1.annotate('', xy=(2, means[2]), xytext=(1, means[1]),
             arrowprops=dict(arrowstyle='<->', color='#d9534f', lw=1.5))
ax1.text(1.5, (means[1]+means[2])/2, 'Emergent\nΔ', ha='center', va='center',
         fontsize=9, color='#d9534f', bbox=dict(facecolor='white', edgecolor='none', pad=1))

# ========== 右图：分组条件差异 ==========
box_data = [coop_df['joint'].values, defect_df['joint'].values]

box = ax2.boxplot(box_data, patch_artist=True, widths=0.5,
                  medianprops={'color': 'black', 'linewidth': 1.2},
                  whiskerprops={'color': 'black', 'linewidth': 0.8},
                  capprops={'color': 'black', 'linewidth': 0.8})

colors = ['#73a9cf', '#d96459']
for patch, color in zip(box['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

# 叠加散点
x_pos = [1, 2]
for x, data in zip(x_pos, box_data):
    x_jitter = np.random.normal(x, 0.04, size=len(data))
    ax2.scatter(x_jitter, data, color='#333333', s=10, alpha=0.5, zorder=3)

# 显著性标注（下移位置，避开顶部框线）
y_max = max(np.max(box_data[0]), np.max(box_data[1]))
h = y_max * 0.12
y_anno = y_max + h * 0.3  # 横线位置整体下移
ax2.plot([1, 1, 2, 2], [y_anno, y_anno+h, y_anno+h, y_anno],
         color='black', linewidth=0.8)

# p值规范写法 + 文字位置下调
p_text = 'p < 0.001' if p_joint < 0.001 else f'p = {p_joint:.3f}'
ax2.text(1.5, y_anno + h * 0.4, p_text,
         ha='center', va='bottom', fontsize=10)

ax2.set_xticks(x_pos)
ax2.set_xticklabels(['Cooperation', 'Defection'], fontsize=11)
ax2.set_ylabel('β₂ cavity count (3-brain joint)', fontsize=11)
ax2.set_title('Condition Difference (All Triads)', fontsize=12, pad=12)
ax2.grid(axis='y', alpha=0.2, linestyle='--')
ax2.set_ylim(bottom=0)

plt.suptitle('Higher-Order Topology in Multi-Brain Interaction (PRDBE-V9)', fontsize=13, y=1.02)
plt.tight_layout()

save_path = "/Users/zhanglei/Desktop/V9_final_irreducibility.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"\n🖼️  最终版结果图已保存至桌面: {save_path}")
plt.close()

print("\n✅  最终版计算与绘图完成。")
