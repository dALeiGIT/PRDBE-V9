import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer

print("⏳ 重新加载 GPT-2...")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModel.from_pretrained("gpt2", output_hidden_states=True)
model.eval()

text = """The concept of topological dark matter in consciousness suggests that there are hidden structures 
that do not emit any signals but shape the entire network. When we analyze the brain as a dynamical system, 
we find that cooperation leads to a dense consensus manifold, while defection creates isolated topological cavities. 
This implies that the geometry of thought is not just a metaphor, but a physical reality encoded in persistent homology."""

inputs = tokenizer(text, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)

hidden_np = outputs.hidden_states[-1].squeeze(0).detach().cpu().numpy()
np.save("hidden_states_88.npy", hidden_np)

print(f"✅ 提取成功！形状: {hidden_np.shape}，已强制保存在当前目录下。")