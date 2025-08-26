#!/usr/bin/env python3
"""
详细解释变换矩阵T的计算过程
"""

import torch
import numpy as np
import ot

def explain_transformation_matrix():
    """
    用简化的例子解释变换矩阵的计算过程
    """
    print("="*60)
    print("变换矩阵计算过程详解")
    print("="*60)
    
    # 简化示例：3个专家，每个专家有4个神经元，每个神经元3维
    num_experts = 3
    num_neurons = 4  # 实际是14336
    dim = 3          # 实际是12288 (3*4096)
    
    print(f"示例设置：{num_experts}个专家，每个专家{num_neurons}个神经元，每个神经元{dim}维")
    print()
    
    # 1. 生成示例专家权重
    torch.manual_seed(42)
    expert_weights = []
    for i in range(num_experts):
        # 为了展示效果，让专家权重有一定相似性但又有差异
        base_weight = torch.randn(num_neurons, dim)
        noise = torch.randn(num_neurons, dim) * 0.3
        expert_weight = base_weight + noise
        expert_weights.append(expert_weight)
    
    w = torch.stack(expert_weights)  # [3, 4, 3]
    print("1. 专家权重矩阵 w:")
    print(f"   形状: {w.shape}")
    for i in range(num_experts):
        print(f"   专家{i}: \n{w[i].numpy()}")
        print()
    
    # 2. 计算重心（这里用简单平均，实际用最优传输）
    wc = w.mean(dim=0)  # [4, 3]
    print("2. 重心权重 wc (简化为平均):")
    print(f"   形状: {wc.shape}")
    print(f"   重心: \n{wc.numpy()}")
    print()
    
    # 3. 为每个专家计算变换
    print("3. 为每个专家计算最优排列:")
    print()
    
    # 权重（在实际代码中是均匀分布）
    measures_weights = torch.ones(num_neurons) / num_neurons
    b = torch.ones(num_neurons) / num_neurons
    
    T = torch.zeros((num_experts, num_neurons), dtype=torch.long)
    
    for i in range(num_experts):
        print(f"   专家 {i}:")
        
        # 4. 计算成本矩阵 - 每个重心神经元到专家神经元的距离
        M_i = ot.utils.dist(wc, w[i])  # [4, 4] 重心神经元 × 专家神经元
        print(f"   成本矩阵 M_{i} (重心神经元 → 专家神经元的距离²):")
        print(f"   {M_i.numpy()}")
        
        # 5. 求解最优传输问题
        T_i = ot.lp.emd(b.numpy(), measures_weights.numpy(), M_i.numpy())
        print(f"   最优传输矩阵 T_{i} (概率分布):")
        print(f"   {T_i}")
        
        # 6. 提取排列（每行最大值的位置）
        perm_i = T_i.argmax(1)
        T[i] = torch.from_numpy(perm_i)
        print(f"   排列向量 perm_{i}: {perm_i}")
        print(f"   含义: 重心神经元j应该对应专家{i}的神经元perm_{i}[j]")
        print()
    
    print("4. 最终变换矩阵 T:")
    print(f"   形状: {T.shape}")
    print(f"   T = \n{T.numpy()}")
    print()
    
    # 7. 验证变换效果
    print("5. 验证变换效果:")
    print("   应用变换后，专家权重应该更接近重心")
    print()
    
    for i in range(num_experts):
        # 原始距离
        original_dist = torch.norm(w[i] - wc, 'fro').item()
        
        # 应用排列后的距离
        permuted_expert = w[i][T[i]]  # 重新排列专家的神经元
        permuted_dist = torch.norm(permuted_expert - wc, 'fro').item()
        
        print(f"   专家{i}: 原始距离={original_dist:.3f}, 排列后距离={permuted_dist:.3f}")
    
    return T

def show_actual_usage():
    """
    展示在实际Mixtral中如何使用变换矩阵
    """
    print("\n" + "="*60)
    print("在Mixtral中的实际使用")
    print("="*60)
    
    print("实际参数:")
    print(f"  - 专家数量: 8")
    print(f"  - 神经元数量: 14336 (intermediate_size)")
    print(f"  - 权重维度: 12288 (3 * 4096, 连接w1+w3+w2)")
    print(f"  - 层数: 32")
    print()
    
    print("变换矩阵T的用途:")
    print("1. 重新排列专家权重，使其更接近重心")
    print("2. 在ResMoE压缩中，计算稀疏残差:")
    print("   residual_i = permuted_expert_i - barycenter")
    print("3. 通过稀疏化残差实现压缩")
    print()
    
    print("在mixtral.py中的使用:")
    print("```python")
    print("T = torch.load(f'./extract_saved-0/T-layer{layer}-ot.pt')")
    print("wdx = weights_permute(wdx, T[idx])  # 应用排列")
    print("wd_res_layer.weight.data = wdx - wd_extract  # 计算残差")
    print("prune.l1_unstructured(wd_res_layer, ...)  # 稀疏化")
    print("```")

if __name__ == "__main__":
    T = explain_transformation_matrix()
    show_actual_usage()
