import os
# 强制离线加载模型，彻底避开网络超时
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
# 【所有参数都在这里，改这一处即可】
# ==================================================
# 文本输入
INPUT_TEXT = """
In the topological analysis of artificial neural networks, the hidden states of a transformer model exhibit complex dynamics. 
When analyzing the multi-agent interaction or the recursive reasoning process, the model generates high-dimensional manifolds. 
It is hypothesized that the topological cavities (Betti-2 numbers) represent the abstract conceptual spaces where reasoning occurs. 
However, the dense attention mechanism often fills these cavities with overly connected weights, resulting in a flattened semantic structure. 
To observe the hidden cavities, one must apply persistent homology on the phase-space embedded trajectories of the latent vectors. 
If the topological dark matter exists in the silicon brain, it will manifest as finite lifetimes of two-dimensional simplicial complexes during the generation of logical contradictions.
"""

# 拓扑参数（与碳基逻辑对齐，适配硅基尺度）
PCA_DIM = 5          # 先降维到5维，滤除噪声
SMOOTH_WIN = 3       # token滑动平滑窗口，消除离散跳变
M_EMBED = 5          # Takens嵌入维度
TAU = 2              # 延迟步长
WINDOW_SIZE = 30     # 滑动窗口大小（token数）
STEP_SIZE = 5        # 窗口滑动步长
# ==================================================

# ==================================================
# 1. 加载模型 + 提取隐藏态
# ==================================================
print("⏳ 正在加载 GPT-2 模型（本地离线加载）...")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2Model.from_pretrained("gpt2", output_hidden_states=True)
model.eval()

inputs = tokenizer(INPUT_TEXT, return_tensors='pt')
n_tokens = inputs['input_ids'].shape[1]
print(f"📝 输入文本共 {n_tokens} 个 Token")

with torch.no_grad():
    outputs = model(**inputs)
# 取倒数第3层，语义信息更丰富，噪声更少
hidden_raw = outputs.hidden_states[-3].squeeze(0).numpy()
print(f"   原始隐藏态形状: {hidden_raw.shape} (token数 × 768维)")

# ==================================================
# 2. 预处理：PCA降维 + 滑动平滑
# ==================================================
print("\n🧹 正在降维 + 平滑去噪...")
# PCA降维
pca = PCA(n_components=PCA_DIM)
hidden_reduced = pca.fit_transform(hidden_raw)
print(f"   PCA降维后: {hidden_reduced.shape}，累计解释方差: {np.sum(pca.explained_variance_ratio_):.3f}")

# 滑动平均平滑，消除token离散跳变
kernel = np.ones(SMOOTH_WIN) / SMOOTH_WIN
hidden_smooth = np.zeros_like(hidden_reduced)
for d in range(PCA_DIM):
    hidden_smooth[:, d] = np.convolve(hidden_reduced[:, d], kernel, mode='same')

print("   滑动平滑完成，满足Takens定理平滑性要求")

# ==================================================
# 3. 核心工具函数：延迟嵌入 + 拓扑计算
# ==================================================
def time_delay_embedding(data, m, tau):
    """多变量时序延迟嵌入，重构相空间点云"""
    n_t, n_d = data.shape
    n_pts = n_t - (m - 1) * tau
    embedded = np.zeros((n_pts, n_d * m))
    for d in range(m):
        embedded[:, d*n_d : (d+1)*n_d] = data[d*tau : n_t - (m-1)*tau + d*tau, :]
    return embedded

def compute_alpha_betti(points_3d):
    """Alpha Complex计算β1、β2总寿命，与碳基计算完全对齐"""
    alpha = gd.AlphaComplex(points=points_3d)
    st = alpha.create_simplex_tree()
    st.compute_persistence()
    
    # β1 一维环
    h1 = st.persistence_intervals_in_dimension(1)
    h1_finite = h1[np.isfinite(h1[:, 1])]
    beta1_life = np.sum(h1_finite[:, 1] - h1_finite[:, 0]) if len(h1_finite) > 0 else 0.0
    
    # β2 二维空洞
    h2 = st.persistence_intervals_in_dimension(2)
    h2_finite = h2[np.isfinite(h2[:, 1])]
    beta2_life = np.sum(h2_finite[:, 1] - h2_finite[:, 0]) if len(h2_finite) > 0 else 0.0
    
    return beta1_life, beta2_life

# ==================================================
# 4. 滑动窗口计算拓扑演化
# ==================================================
print(f"\n🌌 正在滑动窗口计算高阶拓扑演化 (窗口={WINDOW_SIZE}, 步长={STEP_SIZE})...")
beta1_series = []
beta2_series = []
window_idx = []

for i in range(0, len(hidden_smooth) - WINDOW_SIZE + 1, STEP_SIZE):
    window_data = hidden_smooth[i:i+WINDOW_SIZE]
    
    # Takens延迟嵌入
    embedded = time_delay_embedding(window_data, m=M_EMBED, tau=TAU)
    
    # 再降维到3维，适配Alpha Complex
    pca_3d = PCA(n_components=3)
    points_3d = pca_3d.fit_transform(embedded)
    
    # 加极微扰动，避免共面退化
    points_3d += np.random.normal(0, 1e-5, points_3d.shape)
    
    b1, b2 = compute_alpha_betti(points_3d)
    beta1_series.append(b1)
    beta2_series.append(b2)
    window_idx.append(i)

print(f"✅ 计算完成，共扫描 {len(beta1_series)} 个窗口")
print(f"🔹 β1 总寿命范围: {min(beta1_series):.4f} ~ {max(beta1_series):.4f}")
print(f"🔹 β2 总寿命范围: {min(beta2_series):.4f} ~ {max(beta2_series):.4f}")

# ==================================================
# 5. 绘图 + 保存到桌面
# ==================================================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.dpi'] = 300

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(window_idx, beta1_series, label='β₁ (1D loops)', 
        color='#3182bd', marker='o', markersize=4, linewidth=1.5, alpha=0.8)
ax.plot(window_idx, beta2_series, label='β₂ (2D cavities)', 
        color='#d9534f', marker='s', markersize=4, linewidth=1.5, alpha=0.9)

ax.set_xlabel('Token Position (Sliding Window Start)', fontsize=11)
ax.set_ylabel('Total Lifetime', fontsize=11)
ax.set_title('Higher-Order Topology Evolution in GPT-2 Hidden States', fontsize=12, pad=12)
ax.grid(alpha=0.2, linestyle='--')
ax.legend(frameon=False)

plt.tight_layout()
save_path = "/Users/zhanglei/Desktop/V9_silicon_single_baseline.png"
plt.savefig(save_path, bbox_inches='tight')
print(f"\n🖼️  单硅基基线图已保存至桌面: {save_path}")
plt.close()
