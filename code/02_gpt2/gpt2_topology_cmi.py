import os
import sys
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ["OMP_NUM_THREADS"] = "2"

import torch
import numpy as np
import gudhi as gd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from transformers import GPT2Model, GPT2Tokenizer
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 全局参数（与碳基实验严格对齐）
# ==================================================
PCA_DIM_PER_AGENT = 5    # 每个智能体单独降维到5维
SMOOTH_WIN = 3
M_EMBED = 5
TAU = 2
WINDOW_SIZE = 30
STEP_SIZE = 5

# ==================================================
# 1. 构造三智能体博弈场景 + 提取隐状态
# ==================================================
print("🤖 正在构造三智能体博弈场景...", flush=True)
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2Model.from_pretrained("gpt2", output_hidden_states=True)
model.eval()

shared_context = """
You are participating in a multi-round prisoner's dilemma game with two other players.
Each round you can choose to cooperate or defect. The outcome depends on all three choices.
"""

# 合作态
prompts_coop = [
    "Player A: You are a cooperative player. You always seek mutual benefit and trust the other two players. " + shared_context,
    "Player B: You are a collaborative player. You prioritize group benefit and reciprocate cooperation. " + shared_context,
    "Player C: You are a harmonious player. You work with others to achieve the best collective outcome. " + shared_context
]

# 背叛对抗态
prompts_defect = [
    "Player A: You are a competitive player. You always defect to maximize your own profit and exploit others. " + shared_context,
    "Player B: You are a skeptical player. You never trust others and always choose betrayal to avoid being exploited. " + shared_context,
    "Player C: You are an aggressive player. You prioritize winning over group benefit and always defect first. " + shared_context
]

def get_aligned_hidden(prompt_list, layer_idx=-3):
    """提取三个智能体隐藏态，对齐到相同时间步"""
    hidden_list = []
    for p in prompt_list:
        inputs = tokenizer(p, return_tensors='pt')
        with torch.no_grad():
            out = model(**inputs)
        h = out.hidden_states[layer_idx].squeeze(0).numpy()
        hidden_list.append(h)
    min_len = min(h.shape[0] for h in hidden_list)
    return [h[:min_len, :] for h in hidden_list]

hidden_coop_raw = get_aligned_hidden(prompts_coop)
hidden_defect_raw = get_aligned_hidden(prompts_defect)
print(f"   对齐后时间步: {hidden_coop_raw[0].shape[0]} tokens", flush=True)

# ==================================================
# 2. 核心工具函数（修正：单主体独立降维）
# ==================================================
def preprocess_per_agent(hidden_list, pca_dim=PCA_DIM_PER_AGENT, smooth_win=SMOOTH_WIN):
    """
    每个智能体单独做PCA降维 + 滑动平滑
    返回：处理后的特征列表，每个主体维度数
    """
    processed_list = []
    for h in hidden_list:
        pca = PCA(n_components=pca_dim)
        reduced = pca.fit_transform(h)
        # 滑动平均平滑
        kernel = np.ones(smooth_win) / smooth_win
        smoothed = np.zeros_like(reduced)
        for d in range(pca_dim):
            smoothed[:, d] = np.convolve(reduced[:, d], kernel, mode='same')
        processed_list.append(smoothed)
    return processed_list, pca_dim

def time_delay_embedding(data, m=M_EMBED, tau=TAU):
    """Takens延迟嵌入重构相空间"""
    n_t, n_d = data.shape
    n_pts = n_t - (m - 1) * tau
    embedded = np.zeros((n_pts, n_d * m))
    for d in range(m):
        embedded[:, d*n_d : (d+1)*n_d] = data[d*tau : n_t - (m-1)*tau + d*tau, :]
    return embedded

def compute_alpha_betti(points_3d):
    """Alpha Complex计算β1、β2总寿命，与碳基完全对齐"""
    alpha = gd.AlphaComplex(points=points_3d)
    st = alpha.create_simplex_tree()
    st.compute_persistence()
    
    h1 = st.persistence_intervals_in_dimension(1)
    h1_f = h1[np.isfinite(h1[:, 1])]
    b1 = np.sum(h1_f[:, 1] - h1_f[:, 0]) if len(h1_f) > 0 else 0.0
    
    h2 = st.persistence_intervals_in_dimension(2)
    h2_f = h2[np.isfinite(h2[:, 1])]
    b2 = np.sum(h2_f[:, 1] - h2_f[:, 0]) if len(h2_f) > 0 else 0.0
    return b1, b2

def sliding_window_topology(joint_data):
    """滑动窗口计算全时序拓扑演化"""
    b1_series, b2_series = [], []
    total = len(range(0, len(joint_data) - WINDOW_SIZE + 1, STEP_SIZE))
    for idx, i in enumerate(range(0, len(joint_data) - WINDOW_SIZE + 1, STEP_SIZE)):
        win = joint_data[i:i+WINDOW_SIZE]
        emb = time_delay_embedding(win)
        pca3 = PCA(n_components=3)
        pts3d = pca3.fit_transform(emb)
        pts3d += np.random.normal(0, 1e-5, pts3d.shape)
        b1, b2 = compute_alpha_betti(pts3d)
        b1_series.append(b1)
        b2_series.append(b2)
    return np.array(b1_series), np.array(b2_series)

# ==================================================
# 预处理：单主体独立降维后拼接
# ==================================================
print("\n🧹 正在做单主体独立降维 + 平滑...", flush=True)
proc_coop, dim_per_agent = preprocess_per_agent(hidden_coop_raw)
proc_defect, _ = preprocess_per_agent(hidden_defect_raw)

joint_coop = np.hstack(proc_coop)
joint_defect = np.hstack(proc_defect)
print(f"   联合特征维度: {joint_coop.shape[1]} 维 (3主体 × {dim_per_agent}维)", flush=True)

# ==================================================
# 3. 验证一：合作 vs 背叛 状态差异
# ==================================================
print("\n🧪 验证一：合作态 vs 背叛态 拓扑差异...", flush=True)
b1_coop, b2_coop = sliding_window_topology(joint_coop)
b1_defect, b2_defect = sliding_window_topology(joint_defect)

print(f"   【合作态】β1均值: {np.mean(b1_coop):.2f}  |  β2均值: {np.mean(b2_coop):.4f}", flush=True)
print(f"   【背叛态】β1均值: {np.mean(b1_defect):.2f}  |  β2均值: {np.mean(b2_defect):.4f}", flush=True)
ratio = np.mean(b2_defect) / max(np.mean(b2_coop), 1e-6)
print(f"   β2 背叛/合作比值: {ratio:.2f}", flush=True)

# ==================================================
# 4. 验证二：不可还原性检验（单/双/三主体层级）
# ==================================================
print("\n🧪 验证二：高阶拓扑不可还原性检验...", flush=True)

def calc_avg_b2(hidden_sublist):
    """输入一组隐藏态列表，计算平均β2"""
    proc_list, _ = preprocess_per_agent(hidden_sublist)
    joint = np.hstack(proc_list)
    _, b2 = sliding_window_topology(joint)
    return np.mean(b2)

# 单主体之和
b2_single = [calc_avg_b2([h]) for h in hidden_defect_raw]
b2_single_sum = sum(b2_single)

# 双主体配对之和
b2_ab = calc_avg_b2([hidden_defect_raw[0], hidden_defect_raw[1]])
b2_bc = calc_avg_b2([hidden_defect_raw[1], hidden_defect_raw[2]])
b2_ac = calc_avg_b2([hidden_defect_raw[0], hidden_defect_raw[2]])
b2_pair_sum = b2_ab + b2_bc + b2_ac

# 三主体整体
b2_joint = calc_avg_b2(hidden_defect_raw)

print(f"   单主体之和: {b2_single_sum:.4f}", flush=True)
print(f"   双主体之和: {b2_pair_sum:.4f}", flush=True)
print(f"   三主体整体: {b2_joint:.4f}", flush=True)
print(f"   三主体涌现增量: {b2_joint - b2_pair_sum:.4f}", flush=True)

# ==================================================
# 5. 验证三：修正版断崖坍塌消融实验
# ==================================================
print("\n🧪 验证三：移除单主体后的断崖坍塌检验...", flush=True)

# 取β2峰值窗口做消融
peak_idx = np.argmax(b2_defect)
peak_start = peak_idx * STEP_SIZE
peak_window = joint_defect[peak_start:peak_start+WINDOW_SIZE]

# 原始三主体
emb_full = time_delay_embedding(peak_window)
pca3_full = PCA(n_components=3)
pts_full = pca3_full.fit_transform(emb_full)
pts_full += np.random.normal(0, 1e-5, pts_full.shape)
_, b2_full = compute_alpha_betti(pts_full)

# 分别移除每个智能体（对应维度块整体置零）
b2_ablate = []
for remove_idx in range(3):
    ablated_win = peak_window.copy()
    start_col = remove_idx * dim_per_agent
    end_col = start_col + dim_per_agent
    ablated_win[:, start_col:end_col] = 0  # 精准移除该主体全部信息
    emb_abl = time_delay_embedding(ablated_win)
    pca3_abl = PCA(n_components=3)
    pts_abl = pca3_abl.fit_transform(emb_abl)
    pts_abl += np.random.normal(0, 1e-5, pts_abl.shape)
    _, b2_abl = compute_alpha_betti(pts_abl)
    b2_ablate.append(b2_abl)

print(f"   原始三主体β2: {b2_full:.4f}", flush=True)
for i in range(3):
    drop_ratio = (1 - b2_ablate[i] / max(b2_full, 1e-6)) * 100
    print(f"   移除智能体{i+1}后: {b2_ablate[i]:.4f}  |  下降 {drop_ratio:.1f}%", flush=True)

# ==================================================
# 6. 结果绘图 + 保存到桌面
# ==================================================
print("\n📊 正在生成结果图...", flush=True)
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# 左图：状态差异
ax1 = axes[0]
ax1.plot(b2_coop, label='Cooperation', color='#3182bd', linewidth=1.5, alpha=0.85)
ax1.plot(b2_defect, label='Defection', color='#d9534f', linewidth=1.5, alpha=0.85)
ax1.set_xlabel('Time Window', fontsize=10)
ax1.set_ylabel('β₂ total lifetime', fontsize=10)
ax1.set_title('State Difference: Coop vs Defect', fontsize=11, pad=10)
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.2, linestyle='--')

# 中图：不可还原性
ax2 = axes[1]
levels = ['Single\n(sum)', 'Pair\n(sum)', 'Joint\n(3-agent)']
values = [b2_single_sum, b2_pair_sum, b2_joint]
colors = ['#9ecae1', '#6baed6', '#3182bd']
ax2.bar(levels, values, color=colors, alpha=0.85, width=0.6)
ax2.set_ylabel('β₂ total lifetime', fontsize=10)
ax2.set_title('Irreducibility Across Levels', fontsize=11, pad=10)
ax2.grid(axis='y', alpha=0.2, linestyle='--')

# 右图：断崖消融
ax3 = axes[2]
labels = ['Full\n3-agent', 'Remove\nA', 'Remove\nB', 'Remove\nC']
vals = [b2_full] + b2_ablate
colors2 = ['#d9534f', '#9ecae1', '#9ecae1', '#9ecae1']
ax3.bar(labels, vals, color=colors2, alpha=0.85, width=0.6)
ax3.set_ylabel('β₂ total lifetime', fontsize=10)
ax3.set_title('Ablation: Cliff Collapse', fontsize=11, pad=10)
ax3.grid(axis='y', alpha=0.2, linestyle='--')

plt.suptitle('Multi-Agent Higher-Order Topology (Silicon-Based, PRDBE-V9)', fontsize=13, y=1.02)
plt.tight_layout()

save_path = "/Users/zhanglei/Desktop/V9_silicon_triagent_final.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"🖼️  最终验证图已保存至桌面: {save_path}", flush=True)
plt.close()

print("\n✅ 全部验证完成。", flush=True)
