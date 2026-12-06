import mne
import numpy as np
import gudhi as gd
import glob
from scipy.spatial.distance import pdist, squareform
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 1. 加载三脑数据（和之前跑通的逻辑完全一致）
# ==================================================
print("🔍 正在载入 G01 组三脑EEG数据...")
all_set_files = glob.glob("/Users/zhanglei/Desktop/**/*.set", recursive=True)
g01_files = sorted([f for f in all_set_files if 'G01' in f and 'pdfeedback' in f])

epochs1 = mne.io.read_epochs_eeglab(g01_files[0], verbose=False)
epochs2 = mne.io.read_epochs_eeglab(g01_files[1], verbose=False)
epochs3 = mne.io.read_epochs_eeglab(g01_files[2], verbose=False)

trial_idx = 0
trial_1 = epochs1.get_data()[trial_idx]
trial_2 = epochs2.get_data()[trial_idx]
trial_3 = epochs3.get_data()[trial_idx]

print(f"   单被试：{trial_1.shape[0]} 通道 × {trial_1.shape[1]} 时间点")

# ==================================================
# 2. 节点级时间延迟嵌入（方案B核心）
# 每个电极单独做 Takens 嵌入，得到 m 维特征向量
# ==================================================
def channel_embedding(data, m=5, tau=5):
    """
    单通道时序延迟嵌入，输出一个 m 维特征向量
    data: 单通道时间序列 (n_timepoints,)
    m: 嵌入维度
    tau: 延迟步长
    返回: m 维特征向量
    """
    n_t = len(data)
    feat = np.zeros(m)
    for d in range(m):
        # 取延迟后片段的均值作为该维特征，稳定抗噪
        start = d * tau
        end = n_t - (m - 1) * tau + d * tau
        feat[d] = np.mean(data[start:end])
    return feat

def build_node_features(trial_data, m=5, tau=5):
    """给整段试次的所有通道生成嵌入特征"""
    n_ch = trial_data.shape[0]
    feat_mat = np.zeros((n_ch, m))
    for ch in range(n_ch):
        feat_mat[ch, :] = channel_embedding(trial_data[ch, :], m=m, tau=tau)
    # 逐通道归一化
    feat_mat = (feat_mat - feat_mat.mean(axis=1, keepdims=True)) / feat_mat.std(axis=1, keepdims=True)
    return feat_mat

# 嵌入参数
m_embed = 5
tau = 5

print(f"\n🧬 正在做节点级延迟嵌入 (m={m_embed}, tau={tau})...")
feat1 = build_node_features(trial_1, m=m_embed, tau=tau)
feat2 = build_node_features(trial_2, m=m_embed, tau=tau)
feat3 = build_node_features(trial_3, m=m_embed, tau=tau)

# 三脑节点特征拼接：57 节点 × m 维
joint_feat = np.vstack([feat1, feat2, feat3])
print(f"   联合特征矩阵：{joint_feat.shape[0]} 节点 × {joint_feat.shape[1]} 维")

# ==================================================
# 3. 计算节点间余弦距离矩阵
# ==================================================
print("\n📏 计算节点间余弦距离分布...")
cos_dists = pdist(joint_feat, metric='cosine')
dist_matrix = squareform(cos_dists)

print(f"   最小距离: {np.min(cos_dists):.4f}")
print(f"   25% 分位: {np.percentile(cos_dists, 25):.4f}")
print(f"   中位距离: {np.median(cos_dists):.4f}")
print(f"   75% 分位: {np.percentile(cos_dists, 75):.4f}")
print(f"   最大距离: {np.max(cos_dists):.4f}")

# ==================================================
# 4. 持久同调计算函数
# ==================================================
def compute_persistence(dist_mat, max_edge):
    rips = gd.RipsComplex(distance_matrix=dist_mat, max_edge_length=max_edge)
    st = rips.create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    
    # β1
    h1 = st.persistence_intervals_in_dimension(1)
    h1_finite = h1[np.isfinite(h1[:, 1])]
    beta1_life = np.sum(h1_finite[:, 1] - h1_finite[:, 0]) if len(h1_finite) > 0 else 0.0
    
    # β2
    h2 = st.persistence_intervals_in_dimension(2)
    h2_finite = h2[np.isfinite(h2[:, 1])]
    beta2_num = len(h2_finite)
    beta2_life = np.sum(h2_finite[:, 1] - h2_finite[:, 0]) if beta2_num > 0 else 0.0
    
    return beta1_life, beta2_num, beta2_life

# ==================================================
# 5. 阈值扫描
# ==================================================
print("\n🧪 开始多阈值持久同调扫描...")
print("-" * 65)
print(f"{'阈值':<10}{'β1 总寿命':<12}{'β2 空洞数':<12}{'β2 总寿命':<12}")
print("-" * 65)

# 按距离分位数自动生成7个阈值
thresholds = np.linspace(
    np.percentile(cos_dists, 10),
    np.percentile(cos_dists, 85),
    7
)

for th in thresholds:
    b1_life, b2_num, b2_life = compute_persistence(dist_matrix, max_edge=th)
    print(f"{th:<10.4f}{b1_life:<12.4f}{b2_num:<12}{b2_life:<12.4f}")

print("-" * 65)
print("\n✅ 计算完成。")
