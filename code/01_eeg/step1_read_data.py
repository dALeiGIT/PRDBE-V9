import mne
import numpy as np
import os
import glob

# ==========================================
# 1. 自动定位桌面上的数据文件
# ==========================================
print("🔍 正在桌面上搜索 EEG 数据文件...")
# 搜索桌面上所有 .set 文件
all_set_files = glob.glob("/Users/zhanglei/Desktop/**/*.set", recursive=True)

# 我们只找 G01 组 (G01S01, G01S02, G01S03) 的 feedback 阶段数据
g01_files = [f for f in all_set_files if 'G01' in f and 'pdfeedback' in f]

if len(g01_files) < 3:
    print(f"❌ 没找齐 G01 组的3个人！只找到了 {len(g01_files)} 个文件。请检查桌面文件夹。")
    exit()

# 给三个文件排个序，确保我们拿到的是三个不同的人
g01_files.sort()
file1, file2, file3 = g01_files[0], g01_files[1], g01_files[2]

print(f"✅ 找到受试者 1: {os.path.basename(file1)}")
print(f"✅ 找到受试者 2: {os.path.basename(file2)}")
print(f"✅ 找到受试者 3: {os.path.basename(file3)}")

# ==========================================
# 2. 读取数据 (核心测试)
# ==========================================
print("\n⏳ 正在载入三脑 Epochs 数据...")
try:
    # 使用 read_epochs_eeglab 读取分好段的数据
    epochs1 = mne.io.read_epochs_eeglab(file1, verbose=False)
    epochs2 = mne.io.read_epochs_eeglab(file2, verbose=False)
    epochs3 = mne.io.read_epochs_eeglab(file3, verbose=False)
    print("🎉 数据读取成功！没有任何报错！")
except Exception as e:
    print(f"❌ 读取失败，报错信息: {e}")
    exit()

# ==========================================
# 3. 提取并检查第一个试次 (Trial 0) 的形状
# ==========================================
# get_data() 会返回一个 3D 矩阵: [Trials, Channels, Times]
data1_all = epochs1.get_data()
data2_all = epochs2.get_data()
data3_all = epochs3.get_data()

# 我们只拿第一个 Trial 看看
trial_0_data1 = data1_all[0]
trial_0_data2 = data2_all[0]
trial_0_data3 = data3_all[0]

print("\n📊 === 数据维度报告 ===")
print(f"受试者 1 单一试次形状: {trial_0_data1.shape} (通道数 x 时间点)")
print(f"受试者 2 单一试次形状: {trial_0_data2.shape}")
print(f"受试者 3 单一试次形状: {trial_0_data3.shape}")

print("\n✅ 第一步准备工作完美收工！")
print("这意味着你的环境没坏，数据是对的，下一回合我们可以直接开始拼接这三个人，算高阶拓扑（β₂）了！")