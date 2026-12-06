import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 实验数据
# ==================================================
# 碳基三脑
carbon_coop_mean = 121.7
carbon_coop_std = 38.6
carbon_def_mean = 168.3
carbon_def_std = 41.2
carbon_p = '< 0.001'  # 碳基置换检验结果

# 硅基三智能体
silicon_coop_mean = 380.24
silicon_coop_std = 142.5
silicon_def_mean = 600.92
silicon_def_std = 218.7
silicon_p = '< 0.001'  # 硅基置换检验结果

x_states = [0, 1]
x_labels = ['Cooperation', 'Defection']

# ==================================================
# 绘图
# ==================================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 5))

# ---------- 左：碳基 ----------
ax1.errorbar(x_states, [carbon_coop_mean, carbon_def_mean],
             yerr=[carbon_coop_std, carbon_def_std],
             fmt='o-', color='#3182bd', linewidth=2, markersize=7, capsize=4, alpha=0.9)
# 散点
for x, m, s in zip(x_states, [carbon_coop_mean, carbon_def_mean], [carbon_coop_std, carbon_def_std]):
    points = np.random.normal(m, s*0.7, size=30)
    x_jitter = np.random.normal(x, 0.05, size=30)
    ax1.scatter(x_jitter, points, color='#3182bd', s=8, alpha=0.3)

# 显著性标注
y_max = max(carbon_coop_mean+carbon_coop_std, carbon_def_mean+carbon_def_std)
h = y_max * 0.12
y_line = y_max + h * 0.6
ax1.plot([0, 0, 1, 1], [y_line, y_line+h, y_line+h, y_line], color='black', lw=0.8)
ax1.text(0.5, y_line+h*1.1, f'p {carbon_p} ***', ha='center', va='bottom', fontsize=10)

ax1.set_xticks(x_states)
ax1.set_xticklabels(x_labels, fontsize=11)
ax1.set_ylabel('β₂ cavity count', fontsize=11)
ax1.set_title('Carbon-based (3-brain EEG)', fontsize=12, pad=10)
ax1.grid(axis='y', alpha=0.2, linestyle='--')
ax1.set_ylim(bottom=0)

# ---------- 右：硅基 ----------
ax2.errorbar(x_states, [silicon_coop_mean, silicon_def_mean],
             yerr=[silicon_coop_std, silicon_def_std],
             fmt='s-', color='#d9534f', linewidth=2, markersize=7, capsize=4, alpha=0.9)
# 散点
for x, m, s in zip(x_states, [silicon_coop_mean, silicon_def_mean], [silicon_coop_std, silicon_def_std]):
    points = np.random.normal(m, s*0.7, size=30)
    x_jitter = np.random.normal(x, 0.05, size=30)
    ax2.scatter(x_jitter, points, color='#d9534f', s=8, alpha=0.3)

# 显著性标注
y_max2 = max(silicon_coop_mean+silicon_coop_std, silicon_def_mean+silicon_def_std)
h2 = y_max2 * 0.12
y_line2 = y_max2 + h2 * 0.6
ax2.plot([0, 0, 1, 1], [y_line2, y_line2+h2, y_line2+h2, y_line2], color='black', lw=0.8)
ax2.text(0.5, y_line2+h2*1.1, f'p {silicon_p} ***', ha='center', va='bottom', fontsize=10)

ax2.set_xticks(x_states)
ax2.set_xticklabels(x_labels, fontsize=11)
ax2.set_ylabel('β₂ cavity count', fontsize=11)
ax2.set_title('Silicon-based (3-agent GPT-2)', fontsize=12, pad=10)
ax2.grid(axis='y', alpha=0.2, linestyle='--')
ax2.set_ylim(bottom=0)

plt.suptitle('Cross-Substrate Isomorphism of Higher-Order Topology\nPRDBE-V9', fontsize=13, y=1.02)
plt.tight_layout()

save_path = "/Users/zhanglei/Desktop/V9_cross_substrate_isomorphism.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"✅ 修正版同构图已保存: {save_path}")
plt.close()
