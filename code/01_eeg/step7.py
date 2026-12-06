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
# 1. 数据加载与核心计算函数
# ==================================================
print("🔍 正在加载数据...")
data_dir = "/Users/zhanglei/Desktop/Multi-brain experimental data"
all_set_files = glob.glob(f"{data_dir}/*_task-pdfeedback_eeg.set")
group_ids = sorted(list(set([f.split('sub-')[1][:3] for f in all_set_files])))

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
        return len(h2[np.isfinite(h2[:, 1])])
    except:
        return np.nan

def permutation_test(group_a, group_b, n_perm=1000, seed=42):
    np.random.seed(seed)
    real_diff = np.mean(group_b) - np.mean(group_a)
    all_vals = np.concatenate([group_a, group_b])
    n_a = len(group_a)
    perm_diffs = np.zeros(n_perm)
    for i in range(n_perm):
        permuted = np.random.permutation(all_vals)
        perm_diffs[i] = np.mean(permuted[n_a:]) - np.mean(permuted[:n_a])
    p = np.sum(np.abs(perm_diffs) >= np.abs(real_diff)) / n_perm
    return real_diff, p

# ==================================================
# 2. 层级贡献拆分计算
# ==================================================
print("\n🧮 正在进行三级拓扑贡献拆分...")
all_results = []

for group in group_ids:
    print(f"   处理 {group} 组...")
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
        
        b2_1 = compute_beta2_count(t1)
        b2_2 = compute_beta2_count(t2)
        b2_3 = compute_beta2_count(t3)
        single_total = b2_1 + b2_2 + b2_3
        
        b2_12 = compute_beta2_count(t1, t2)
        b2_23 = compute_beta2_count(t2, t3)
        b2_13 = compute_beta2_count(t1, t3)
        pair_total = b2_12 + b2_23 + b2_13
        
        joint_total = compute_beta2_count(t1, t2, t3)
        
        pair_increment = pair_total - single_total
        triad_emergence = joint_total - pair_total
        
        condition = 'coop' if i in coop_idx else 'defect'
        all_results.append({
            'group': group, 'trial': i, 'condition': condition,
            'single_total': single_total,
            'pair_increment': pair_increment,
            'triad_emergence': triad_emergence,
            'joint_total': joint_total
        })

df = pd.DataFrame(all_results)
print("✅ 拆分计算完成")

# ==================================================
# 3. 各层级组间差异检验
# ==================================================
coop = df[df['condition'] == 'coop']
defect = df[df['condition'] == 'defect']

print("\n" + "="*70)
print("📊 === Contribution Decomposition & Permutation Test ===")
print("="*70)

levels = [
    ('Single-brain intrinsic', 'single_total'),
    ('Pair-induced increment', 'pair_increment'),
    ('Triad-specific emergence', 'triad_emergence'),
    ('Joint 3-brain total', 'joint_total')
]

for name, col in levels:
    m_coop = coop[col].mean()
    m_defect = defect[col].mean()
    diff, p = permutation_test(coop[col].values, defect[col].values)
    sig = 'p < 0.05 *' if p < 0.05 else 'n.s.'
    print(f"\n【{name}】")
    print(f"  Cooperation: {m_coop:.2f} ± {coop[col].std():.2f}")
    print(f"  Defection:   {m_defect:.2f} ± {defect[col].std():.2f}")
    print(f"  Difference: {diff:.2f}  |  {sig} (p = {p:.4f})")

print("\n" + "="*70)

# ==================================================
# 4. 修正后绘图（全英文标签，无乱码）
# ==================================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, ax = plt.subplots(figsize=(7.5, 5))

x = np.arange(4)
width = 0.35
coop_means = [coop[col].mean() for _, col in levels]
defect_means = [defect[col].mean() for _, col in levels]
coop_std = [coop[col].std() for _, col in levels]
defect_std = [defect[col].std() for _, col in levels]

bars1 = ax.bar(x - width/2, coop_means, width, yerr=coop_std, capsize=3,
               label='Cooperation', color='#73a9cf', alpha=0.85)
bars2 = ax.bar(x + width/2, defect_means, width, yerr=defect_std, capsize=3,
               label='Defection', color='#d96459', alpha=0.85)

# 标注显著性星号
for i, (_, col) in enumerate(levels):
    _, p = permutation_test(coop[col].values, defect[col].values)
    y_max = max(coop_means[i]+coop_std[i], defect_means[i]+defect_std[i])
    h = abs(y_max) * 0.12
    if p < 0.05:
        ax.plot([i-width/2, i-width/2, i+width/2, i+width/2],
                [y_max+h*0.4, y_max+h*1.1, y_max+h*1.1, y_max+h*0.4],
                color='black', lw=0.8)
        ax.text(i, y_max+h*1.2, '*', ha='center', fontsize=13)

ax.axhline(y=0, color='black', lw=0.6, alpha=0.6)
ax.set_xticks(x)
ax.set_xticklabels([n for n, _ in levels], fontsize=9.5)
ax.set_ylabel('β₂ cavity count', fontsize=11)
ax.set_title('Contribution Decomposition & Condition Difference', fontsize=12, pad=12)
ax.legend(frameon=False, loc='upper right')
ax.grid(axis='y', alpha=0.2, linestyle='--')

plt.tight_layout()
save_path = "/Users/zhanglei/Desktop/V9_decomposition_validation.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"\n🖼️  层级拆分验证图已保存至桌面: {save_path}")
plt.close()
