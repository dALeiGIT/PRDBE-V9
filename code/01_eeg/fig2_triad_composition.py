import mne
import numpy as np
import gudhi as gd
import glob
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 1. 数据加载与节点级嵌入
# ==================================================
print("🔍 正在加载数据...")
data_dir = "/Users/zhanglei/Desktop/Multi-brain experimental data"
all_set_files = glob.glob(f"{data_dir}/*_task-pdfeedback_eeg.set")
group_ids = sorted(list(set([f.split('sub-')[1][:3] for f in all_set_files])))

n_ch_per_brain = 19  # 每个大脑19个电极

def channel_delay_feat(ts, m=6, tau=4):
    n = len(ts)
    feat = np.zeros(m)
    for d in range(m):
        start = d * tau
        end = n - (m - 1) * tau + d
        feat[d] = np.mean(ts[start:end])
    return feat

def build_node_features(trial_data, m=6, tau=4):
    n_ch = trial_data.shape[0]
    feat = np.zeros((n_ch, m))
    for ch in range(n_ch):
        feat[ch] = channel_delay_feat(trial_data[ch], m=m, tau=tau)
    feat = (feat - feat.mean(axis=1, keepdims=True)) / feat.std(axis=1, keepdims=True)
    return feat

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
# 2. 节点级三角形分类统计
# ==================================================
print("\n🧮 正在进行节点级跨脑结构分类...")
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
        
        # 节点级嵌入 + 余弦距离矩阵
        feat1 = build_node_features(t1)
        feat2 = build_node_features(t2)
        feat3 = build_node_features(t3)
        joint_feat = np.vstack([feat1, feat2, feat3])
        
        dist_vec = pdist(joint_feat, metric='cosine')
        dist_mat = squareform(dist_vec)
        
        # 构建 Rips 复形（阈值取中位数，保证有足够三角形）
        threshold = np.median(dist_vec)
        rips = gd.RipsComplex(distance_matrix=dist_mat, max_edge_length=threshold)
        st = rips.create_simplex_tree(max_dimension=2)
        
        # 遍历所有三角形，按所属大脑分类
        count_within = 0
        count_cross2 = 0
        count_cross3 = 0
        
        for simplex, _ in st.get_simplices():
            if len(simplex) == 3:  # 只统计2-单纯形（三角形）
                brains = set()
                for v in simplex:
                    if v < n_ch_per_brain:
                        brains.add(0)
                    elif v < 2 * n_ch_per_brain:
                        brains.add(1)
                    else:
                        brains.add(2)
                n_b = len(brains)
                if n_b == 1:
                    count_within += 1
                elif n_b == 2:
                    count_cross2 += 1
                else:
                    count_cross3 += 1
        
        total_tri = count_within + count_cross2 + count_cross3
        ratio_cross3 = count_cross3 / total_tri if total_tri > 0 else 0
        
        condition = 'coop' if i in coop_idx else 'defect'
        all_results.append({
            'group': group, 'trial': i, 'condition': condition,
            'tri_within': count_within,
            'tri_cross2': count_cross2,
            'tri_cross3': count_cross3,
            'ratio_cross3': ratio_cross3
        })

df = pd.DataFrame(all_results)
print("✅ 分类统计完成")

# ==================================================
# 3. 组间差异检验
# ==================================================
coop = df[df['condition'] == 'coop']
defect = df[df['condition'] == 'defect']

print("\n" + "="*70)
print("📊 === Cross-Brain Triangle Classification ===")
print("="*70)

metrics = [
    ('Within-brain triangles', 'tri_within'),
    ('Pair-cross triangles', 'tri_cross2'),
    ('Triad-global triangles', 'tri_cross3'),
    ('Triad-global proportion', 'ratio_cross3')
]

for name, col in metrics:
    m_c = coop[col].mean()
    m_d = defect[col].mean()
    diff, p = permutation_test(coop[col].values, defect[col].values)
    sig = '✅ p<0.05' if p < 0.05 else '❌ n.s.'
    print(f"\n【{name}】")
    print(f"  Cooperation: {m_c:.1f} ± {coop[col].std():.1f}")
    print(f"  Defection:   {m_d:.1f} ± {defect[col].std():.1f}")
    print(f"  Difference: {diff:+.1f}  |  p = {p:.4f}  {sig}")

print("\n" + "="*70)

# ==================================================
# 4. 修正后绘图
# ==================================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 5))

# 左图：三类三角形绝对数量
x = np.arange(3)
width = 0.35
labels = ['Within-brain', 'Pair-cross', 'Triad-global']
coop_means = [coop['tri_within'].mean(), coop['tri_cross2'].mean(), coop['tri_cross3'].mean()]
defect_means = [defect['tri_within'].mean(), defect['tri_cross2'].mean(), defect['tri_cross3'].mean()]
coop_std = [coop['tri_within'].std(), coop['tri_cross2'].std(), coop['tri_cross3'].std()]
defect_std = [defect['tri_within'].std(), defect['tri_cross2'].std(), defect['tri_cross3'].std()]

ax1.bar(x - width/2, coop_means, width, yerr=coop_std, capsize=3, label='Cooperation', color='#73a9cf', alpha=0.85)
ax1.bar(x + width/2, defect_means, width, yerr=defect_std, capsize=3, label='Defection', color='#d96459', alpha=0.85)

# 显著性标注
for i, col in enumerate(['tri_within', 'tri_cross2', 'tri_cross3']):
    _, p = permutation_test(coop[col].values, defect[col].values)
    y_max = max(coop_means[i]+coop_std[i], defect_means[i]+defect_std[i])
    h = y_max * 0.1
    if p < 0.05:
        ax1.plot([i-width/2, i-width/2, i+width/2, i+width/2],
                [y_max+h*0.4, y_max+h*1.1, y_max+h*1.1, y_max+h*0.4],
                color='black', lw=0.8)
        ax1.text(i, y_max+h*1.2, '*', ha='center', fontsize=13)

ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=10)
ax1.set_ylabel('Count of 2-simplices', fontsize=11)
ax1.set_title('Triangle Classification by Brain Origin', fontsize=12, pad=12)
ax1.legend(frameon=False)
ax1.grid(axis='y', alpha=0.2, linestyle='--')

# 右图：三脑全局三角形占比
box_data = [coop['ratio_cross3'].values, defect['ratio_cross3'].values]
box = ax2.boxplot(box_data, patch_artist=True, widths=0.5,
                  medianprops={'color': 'black', 'linewidth': 1.2},
                  whiskerprops={'color': 'black', 'linewidth': 0.8},
                  capprops={'color': 'black', 'linewidth': 0.8})
colors = ['#73a9cf', '#d96459']
for patch, color in zip(box['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

for x_pos, data in zip([1,2], box_data):
    x_jitter = np.random.normal(x_pos, 0.04, size=len(data))
    ax2.scatter(x_jitter, data, color='#333333', s=10, alpha=0.5, zorder=3)

_, p_ratio = permutation_test(coop['ratio_cross3'].values, defect['ratio_cross3'].values)
y_max = max(np.max(box_data[0]), np.max(box_data[1]))
h = y_max * 0.12
ax2.plot([1,1,2,2], [y_max+h*0.3, y_max+h*1.1, y_max+h*1.1, y_max+h*0.3], color='black', lw=0.8)
ax2.text(1.5, y_max+h*1.2, f'p = {p_ratio:.3f}', ha='center', va='bottom', fontsize=10)

ax2.set_xticks([1,2])
ax2.set_xticklabels(['Cooperation', 'Defection'], fontsize=11)
ax2.set_ylabel('Proportion of triad-global triangles', fontsize=11)
ax2.set_title('Global Higher-Order Structure Proportion', fontsize=12, pad=12)
ax2.grid(axis='y', alpha=0.2, linestyle='--')

plt.suptitle('Cross-Brain Structure Validation (PRDBE-V9)', fontsize=13, y=1.02)
plt.tight_layout()

save_path = "/Users/zhanglei/Desktop/V9_crossbrain_validation_fixed.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"\n🖼️  修正后跨脑结构验证图已保存至桌面: {save_path}")
plt.close()
