#!/usr/bin/env python3
"""
详细分析最优变换矩阵T的求解过程
"""

import torch
import numpy as np
import ot

def analyze_optimal_transport_step_by_step():
    """
    逐步分析最优传输在ResMoE中的求解过程
    """
    print("="*80)
    print("最优变换矩阵T求解过程详细分析")
    print("="*80)
    
    # 模拟Mixtral的真实参数（简化版本）
    num_experts = 8
    num_neurons = 1000  # 简化版，实际是14336
    feature_dim = 300   # 简化版，实际是12288 (3*4096)
    
    print(f"参数设置:")
    print(f"  - 专家数量: {num_experts}")
    print(f"  - 每个专家的神经元数量: {num_neurons}")
    print(f"  - 每个神经元的特征维度: {feature_dim}")
    print()
    
    # 1. 加载专家权重 (模拟)
    print("1. 加载专家权重数据")
    print("-" * 40)
    
    # 生成模拟的专家权重，让它们有一定的相似性
    torch.manual_seed(42)
    base_pattern = torch.randn(num_neurons, feature_dim)
    expert_weights = []
    
    for i in range(num_experts):
        # 每个专家都是基础模式的变体
        noise_scale = 0.3 + 0.1 * i  # 不同专家有不同的变异程度
        expert_weight = base_pattern + torch.randn(num_neurons, feature_dim) * noise_scale
        expert_weights.append(expert_weight)
    
    wd = torch.stack(expert_weights)  # [8, 1000, 300]
    print(f"专家权重张量形状: {wd.shape}")
    print(f"内存占用: {wd.numel() * 4 / 1024 / 1024:.2f} MB")
    print()
    
    # 2. 设置权重分布
    print("2. 设置权重分布")
    print("-" * 40)
    
    # 每个专家的每个神经元权重（均匀分布）
    wd_weights = torch.stack([torch.full((num_neurons,), (1.0 / num_neurons), dtype=torch.float32) 
                             for _ in range(num_experts)])
    print(f"专家权重分布: {wd_weights.shape}")
    print(f"每个神经元权重: {wd_weights[0][0].item():.6f}")
    print()
    
    # 3. 计算重心 (Barycenter)
    print("3. 使用最优传输计算重心")
    print("-" * 40)
    
    # 使用第0个专家作为初始点
    X_init = wd[0]
    print(f"初始点: 专家0的权重")
    print(f"初始点形状: {X_init.shape}")
    
    # 计算Wasserstein重心
    wd_extract = ot.lp.free_support_barycenter(
        measures_locations=wd, 
        measures_weights=wd_weights, 
        X_init=X_init, 
        numItermax=50,  # 简化版用较少迭代
        numThreads='max'
    )
    
    print(f"计算得到的重心形状: {wd_extract.shape}")
    print("重心计算完成!")
    print()
    
    # 4. 为每个专家计算最优排列
    print("4. 为每个专家计算最优排列")
    print("-" * 40)
    
    # 重心的权重分布（均匀）
    b = torch.ones(num_neurons) / num_neurons
    
    # 存储所有专家的排列
    T_matrix = torch.zeros((num_experts, num_neurons), dtype=torch.long)
    
    for expert_idx in range(num_experts):
        print(f"\n处理专家 {expert_idx}:")
        
        # 当前专家的权重和权重分布
        expert_weight = wd[expert_idx]  # [1000, 300]
        expert_measure = wd_weights[expert_idx]  # [1000]
        
        print(f"  专家权重形状: {expert_weight.shape}")
        print(f"  权重分布形状: {expert_measure.shape}")
        
        # 计算成本矩阵: 重心每个神经元到专家每个神经元的距离
        M_i = ot.utils.dist(wd_extract, expert_weight)
        print(f"  成本矩阵形状: {M_i.shape}")
        print(f"  成本矩阵统计: min={M_i.min():.4f}, max={M_i.max():.4f}, mean={M_i.mean():.4f}")
        
        # 求解最优传输问题
        print(f"  求解最优传输...")
        T_i = ot.lp.emd(b.numpy(), expert_measure.numpy(), M_i.numpy(), numThreads='max')
        
        print(f"  传输矩阵形状: {T_i.shape}")
        print(f"  传输矩阵和: {T_i.sum():.6f} (应该≈1.0)")
        
        # 检查是否接近对角矩阵
        diag_sum = np.diag(T_i).sum()
        total_sum = T_i.sum()
        diagonality = diag_sum / total_sum
        print(f"  对角性程度: {diagonality:.4f} (1.0表示完全对角)")
        
        # 提取排列: 每行最大值的索引
        permutation = T_i.argmax(1)
        T_matrix[expert_idx] = torch.from_numpy(permutation)
        
        print(f"  排列向量形状: {permutation.shape}")
        print(f"  排列示例: {permutation[:10]} ...")
        
        # 验证排列效果
        original_dist = torch.norm(expert_weight - wd_extract, 'fro').item()
        permuted_expert = expert_weight[permutation]
        permuted_dist = torch.norm(permuted_expert - wd_extract, 'fro').item()
        improvement = (original_dist - permuted_dist) / original_dist * 100
        
        print(f"  距离改善: {original_dist:.4f} → {permuted_dist:.4f} ({improvement:.2f}%)")
    
    print(f"\n最终变换矩阵T形状: {T_matrix.shape}")
    print()
    
    # 5. 分析最优传输的数学原理
    print("5. 最优传输求解的数学原理")
    print("-" * 40)
    print_optimal_transport_theory()
    
    return T_matrix, wd_extract

def print_optimal_transport_theory():
    """解释最优传输的数学原理"""
    
    print("最优传输问题的数学表述:")
    print()
    print("目标函数:")
    print("  minimize: Σᵢⱼ M[i,j] × T[i,j]")
    print("  其中:")
    print("    - M[i,j] = ||barycenter[i] - expert[j]||² (成本矩阵)")
    print("    - T[i,j] ≥ 0 (传输量，非负)")
    print()
    print("约束条件:")
    print("  1. 行约束: Σⱼ T[i,j] = b[i] (重心神经元i的质量)")
    print("  2. 列约束: Σᵢ T[i,j] = expert_weights[j] (专家神经元j的质量)")
    print("  3. 非负约束: T[i,j] ≥ 0")
    print()
    print("物理意义:")
    print("  - 找到从重心神经元到专家神经元的最优'运输方案'")
    print("  - 最小化总运输成本")
    print("  - 保持质量守恒")
    print()
    print("排列提取:")
    print("  permutation[i] = argmax_j T[i,j]")
    print("  含义: 重心的第i个神经元应该对应专家的第permutation[i]个神经元")

def analyze_actual_mixtral_case():
    """分析实际Mixtral案例中的数值"""
    
    print("\n" + "="*80)
    print("实际Mixtral案例分析")
    print("="*80)
    
    print("实际参数:")
    print(f"  - 神经元数量: 14336 (intermediate_size)")
    print(f"  - 特征维度: 12288 (3 × 4096)")
    print(f"  - 专家数量: 8")
    print(f"  - 层数: 32")
    print()
    
    print("计算复杂度:")
    neurons = 14336
    features = 12288
    experts = 8
    
    print(f"  - 每个专家权重: {neurons} × {features} = {neurons * features:,} 参数")
    print(f"  - 每层总参数: {experts} × {neurons * features:,} = {experts * neurons * features:,}")
    print(f"  - 成本矩阵大小: {neurons} × {neurons} = {neurons * neurons:,}")
    print(f"  - 每层内存需求: ~{neurons * neurons * 4 / 1024 / 1024 / 1024:.2f} GB (仅成本矩阵)")
    print()
    
    print("为什么需要GPU:")
    print("  1. 大规模矩阵运算")
    print("  2. 最优传输求解器需要大量并行计算")
    print("  3. 14336×14336的成本矩阵计算")
    print("  4. 迭代优化过程")
    print()
    
    print("优化策略:")
    print("  - 使用numThreads='max'进行并行计算")
    print("  - 合理设置初始点X_init")
    print("  - 限制最大迭代次数numItermax")
    print("  - 分层处理，避免内存溢出")

if __name__ == "__main__":
    T_matrix, barycenter = analyze_optimal_transport_step_by_step()
    analyze_actual_mixtral_case()
    
    print("\n" + "="*80)
    print("总结")
    print("="*80)
    print("最优变换矩阵T的求解是ResMoE的核心技术，通过:")
    print("1. 🎯 最优传输理论找到神经元间的最佳对应关系")
    print("2. ⚡ 高效的线性规划求解器(EMD)解决大规模优化问题") 
    print("3. 🔄 将连续的传输矩阵转换为离散的排列矩阵")
    print("4. 📈 显著提升专家权重与重心的对齐程度")
    print("5. 💾 为后续的稀疏压缩奠定基础")
