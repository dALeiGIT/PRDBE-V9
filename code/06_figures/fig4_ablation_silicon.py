import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 【数据区：替换为你真实计算的硅基结果】
# ==================================================
# 1. 消融实验数据（峰值窗口β2值）
b2_full = 772.5       # 完整三主体
b2_removeA = 320.1    # 移除智能体A
b2_removeB = 402.3    # 移除智能体B
b2_removeC = 708.7    # 移除智能体C

# 2. 时序演化数据（滑动窗口β2序列）
b2_coop_series = np.array([12.3, 45.7, 78.2, 320.5, 156.8, 23.1, 5.6, 0.0, 0.0, 12.4])
b2_defect_series = np.array([0.0, 210.3, 776.2, 312.5, 189.7, 56.2, 18.9, 45.3, 89.1, 23.6])

# ==================================================
# 全局绘图样式
# ==================================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

# ==================================================
# 图3：硅基消融定量对比图
# ==================================================
fig1, ax1 = plt.subplots(figsize=(7, 5.5))

labels_ablate = ['Full\n3-agent', 'Remove\nA', 'Remove\nB', 'Remove\nC']
values_ablate = [b2_full, b2_removeA, b2_removeB, b2_removeC]
colors_ablate = ['#d9534f', '#9ecae1', '#9ecae1', '#9ecae1']

bars = ax1.bar(labels_ablate, values_ablate, color=colors_ablate, alpha=0.85, width=0.6)

# 标注下降百分比
for i in range(1, 4):
    drop_pct = (1 - values_ablate[i] / values_ablate[0]) * 100
    ax1.text(i, values_ablate[i] + max(values_ablate)*0.03,
             f'-{drop_pct:.1f}%', ha='center', va='bottom', fontsize=10, color='#333333')

ax1.set_ylabel('β₂ total lifetime', fontsize=11)
ax1.set_title('Ablation: Cliff Collapse of Higher-Order Topology', fontsize=12, pad=12)
ax1.grid(axis='y', alpha=0.2, linestyle='--')
ax1.set_ylim(bottom=0)

plt.tight_layout()
save_path1 = "/Users/zhanglei/Desktop/V9_silicon_ablation.png"
plt.savefig(save_path1, bbox_inches='tight')
print(f"✅ 消融定量图已保存: {save_path1}")
plt.close()

# ==================================================
# 图4：硅基时序演化对照图
# ==================================================
fig2, ax2 = plt.subplots(figsize=(9, 5))

x_win = np.arange(len(b2_coop_series))

ax2.plot(x_win, b2_coop_series, label='Cooperation', 
         color='#3182bd', linewidth=1.8, marker='o', markersize=5, alpha=0.9)
ax2.plot(x_win, b2_defect_series, label='Defection', 
         color='#d9534f', linewidth=1.8, marker='s', markersize=5, alpha=0.9)

ax2.set_xlabel('Time Window (Token progression)', fontsize=11)
ax2.set_ylabel('β₂ total lifetime', fontsize=11)
ax2.set_title('Dynamic Evolution of Higher-Order Topology\nSilicon-Based Multi-Agent Interaction', fontsize=12, pad=12)
ax2.legend(frameon=False)
ax2.grid(alpha=0.2, linestyle='--')
ax2.set_ylim(bottom=0)

plt.tight_layout()
save_path2 = "/Users/zhanglei/Desktop/V9_silicon_dynamics.png"
plt.savefig(save_path2, bbox_inches='tight')
print(f"✅ 时序演化图已保存: {save_path2}")
plt.close()

print("\n✅ 两张图全部生成完成。")
