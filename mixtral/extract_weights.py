#!/usr/bin/env python3
"""
提取Mixtral模型的专家权重并保存到wd_layer目录
"""

import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

def extract_expert_weights(model_id="mistralai/Mixtral-8x7B-v0.1"):
    """提取并保存每层专家的权重"""
    
    print("正在加载Mixtral模型...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        device_map="auto", 
        torch_dtype=torch.bfloat16
    )
    
    # 创建保存目录
    os.makedirs('wd_layer', exist_ok=True)
    
    print("正在提取专家权重...")
    
    # Mixtral有32层
    for layer_idx in tqdm(range(32), desc="提取层"):
        layer = model.model.layers[layer_idx]
        moe = layer.block_sparse_moe
        
        expert_weights = []
        
        # 每层有8个专家
        for expert_idx in range(8):
            expert = moe.experts[expert_idx]
            
            # 连接w1, w3, w2权重 (按照代码中的格式)
            # w1: gate projection, w3: up projection, w2: down projection
            w1 = expert.w1.weight  # [intermediate_size, hidden_size]
            w3 = expert.w3.weight  # [intermediate_size, hidden_size] 
            w2 = expert.w2.weight.T  # [hidden_size, intermediate_size] -> [intermediate_size, hidden_size]
            
            # 按照mixtral-ot.py中的格式连接
            expert_weight = torch.cat((w1, w3, w2), dim=1)  # [intermediate_size, 3*hidden_size]
            expert_weights.append(expert_weight.cpu().float())
        
        # 保存该层所有专家的权重
        layer_weights = torch.stack(expert_weights)  # [8, intermediate_size, 3*hidden_size]
        
        save_path = f'wd_layer/layer-{layer_idx}.pt'
        torch.save(layer_weights, save_path)
        print(f"已保存第 {layer_idx} 层权重到 {save_path}")
    
    print("专家权重提取完成!")
    return True

if __name__ == "__main__":
    extract_expert_weights()
