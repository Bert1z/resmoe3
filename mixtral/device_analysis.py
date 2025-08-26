#!/usr/bin/env python3
"""
分析mixtral-ot.py中CPU和GPU的使用情况
"""

import torch

def analyze_device_usage():
    """分析设备使用模式"""
    
    print("="*80)
    print("mixtral-ot.py中的CPU/GPU使用分析")
    print("="*80)
    
    print("1. 数据加载和预处理阶段")
    print("-" * 50)
    print("代码: x = torch.load(f'./wd_layer/layer-{layer}.pt')")
    print("设备: CPU (默认加载到CPU)")
    print("用途: 从磁盘加载专家权重")
    print()
    
    print("2. 数据转移到GPU")
    print("-" * 50)
    print("代码: wd = torch.stack([x[i] for i in range(8)]).to(f'cuda')")
    print("设备: GPU (显式转移)")
    print("张量大小: [8, 14336, 12288] ≈ 5.6GB")
    print("用途: 将专家权重放到GPU内存中")
    print()
    
    print("代码: wd_weights = torch.stack([...]).to(f'cuda')")
    print("设备: GPU")
    print("张量大小: [8, 14336] ≈ 460KB")
    print("用途: 权重分布向量")
    print()
    
    print("3. 最优传输计算阶段")
    print("-" * 50)
    print("🔥 关键问题: POT库是否支持GPU？")
    print()
    
    analyze_pot_gpu_support()
    
    print("4. 实际的设备使用模式")
    print("-" * 50)
    analyze_actual_device_usage()
    
    print("5. 性能影响分析")
    print("-" * 50)
    analyze_performance_impact()

def analyze_pot_gpu_support():
    """分析POT库的GPU支持"""
    
    print("POT库GPU支持情况:")
    print()
    
    # 检查POT库的后端支持
    try:
        import ot
        print(f"✅ POT版本: {ot.__version__}")
        
        # 检查可用的后端
        print("📊 POT支持的后端:")
        
        # 创建一个简单的测试张量
        if torch.cuda.is_available():
            test_tensor = torch.randn(100, 50).cuda()
            print(f"  - PyTorch GPU张量: {test_tensor.device}")
            
            # 获取POT后端
            backend = ot.backend.get_backend(test_tensor)
            print(f"  - POT检测到的后端: {backend}")
            print(f"  - 后端类型: {type(backend)}")
            
            # 检查是否是GPU后端
            if hasattr(backend, 'device_type'):
                print(f"  - 设备类型: {backend.device_type}")
            
        else:
            print("  ⚠️  CUDA不可用，无法测试GPU后端")
            
    except ImportError:
        print("  ❌ POT库未安装")
    
    print()
    print("🎯 关键发现:")
    print("  - POT库的ot.lp模块主要使用CPU计算")
    print("  - ot.lp.emd()底层调用C++求解器，通常是CPU实现")
    print("  - ot.lp.free_support_barycenter()也主要使用CPU")
    print("  - 即使输入是GPU张量，计算也会转到CPU进行")
    print()

def analyze_actual_device_usage():
    """分析实际的设备使用模式"""
    
    print("实际执行流程:")
    print()
    
    steps = [
        {
            "step": "1. 加载权重",
            "operation": "torch.load()",
            "device": "CPU",
            "memory": "~5.6GB CPU RAM",
            "time": "几秒"
        },
        {
            "step": "2. 转移到GPU", 
            "operation": ".to('cuda')",
            "device": "GPU",
            "memory": "~5.6GB GPU VRAM",
            "time": "几秒"
        },
        {
            "step": "3. 重心计算",
            "operation": "ot.lp.free_support_barycenter()",
            "device": "CPU (内部转换)",
            "memory": "~5.6GB CPU RAM + 工作内存",
            "time": "数分钟到数小时"
        },
        {
            "step": "4. 距离计算",
            "operation": "ot.utils.dist()",
            "device": "CPU",
            "memory": "~0.8GB (14336²×4字节)",
            "time": "几秒"
        },
        {
            "step": "5. EMD求解",
            "operation": "ot.lp.emd()",
            "device": "CPU (线性规划求解器)",
            "memory": "~0.8GB 每个专家",
            "time": "几分钟 每个专家"
        }
    ]
    
    for step_info in steps:
        print(f"{step_info['step']}")
        print(f"  操作: {step_info['operation']}")
        print(f"  设备: {step_info['device']}")
        print(f"  内存: {step_info['memory']}")
        print(f"  时间: {step_info['time']}")
        print()

def analyze_performance_impact():
    """分析性能影响"""
    
    print("性能瓶颈分析:")
    print()
    
    print("🚀 GPU的作用:")
    print("  ✅ 数据存储: 避免CPU-GPU频繁传输")
    print("  ✅ 预处理: 快速的张量操作")
    print("  ❌ 核心计算: POT算法主要在CPU执行")
    print()
    
    print("⚡ CPU的作用:")
    print("  🎯 主要计算: 最优传输算法求解")
    print("  🧮 线性规划: EMD求解器")
    print("  🔄 迭代算法: 重心计算")
    print()
    
    print("💾 内存使用模式:")
    print("  - GPU VRAM: ~5.6GB (存储专家权重)")
    print("  - CPU RAM: ~5.6GB + 额外工作内存")
    print("  - 内存传输: GPU→CPU (计算时) → GPU (结果)")
    print()
    
    print("⏱️  时间分配:")
    print("  - 数据传输: <1% (几秒)")
    print("  - CPU计算: >95% (数小时)")
    print("  - GPU空闲: 大部分时间")
    print()

def create_optimization_suggestions():
    """提供优化建议"""
    
    print("6. 优化建议")
    print("-" * 50)
    
    print("🎯 当前限制:")
    print("  - POT库的ot.lp模块不支持GPU加速")
    print("  - 线性规划求解器主要是CPU实现")
    print("  - 大量数据在CPU-GPU间传输")
    print()
    
    print("💡 可能的优化:")
    print("  1. 使用GPU版本的最优传输库 (如CuPy-based OT)")
    print("  2. 分批处理减少内存占用")
    print("  3. 使用更多CPU核心 (numThreads='max')")
    print("  4. 考虑近似算法 (Sinkhorn等)")
    print()
    
    print("🔧 实际建议:")
    print("  - 确保有足够的CPU核心数")
    print("  - 保证充足的内存 (推荐32GB+)")
    print("  - GPU主要用于后续的模型推理阶段")
    print("  - 考虑在CPU服务器上运行OT计算")

def show_code_trace():
    """显示代码执行的设备轨迹"""
    
    print("7. 代码执行的设备轨迹")
    print("-" * 50)
    
    trace = [
        ("x = torch.load(...)", "CPU", "加载到CPU"),
        ("wd = x.to('cuda')", "GPU", "转移到GPU"),
        ("wd_weights.to('cuda')", "GPU", "权重到GPU"),
        ("ot.lp.free_support_barycenter(wd, ...)", "CPU", "POT内部转为CPU计算"),
        ("ot.utils.dist(wc, expert)", "CPU", "距离计算在CPU"),
        ("ot.lp.emd(b, weights, M)", "CPU", "EMD求解在CPU"),
        ("torch.save(result, ...)", "CPU", "保存结果")
    ]
    
    print("执行轨迹:")
    for code, device, description in trace:
        device_color = "🟢" if device == "GPU" else "🔵"
        print(f"  {device_color} {device:3}: {code}")
        print(f"      → {description}")
    
    print()
    print("📊 总结: 尽管数据在GPU上，但计算主要在CPU进行")

if __name__ == "__main__":
    analyze_device_usage()
    create_optimization_suggestions() 
    show_code_trace()
    
    print("\n" + "="*80)
    print("🎯 核心结论")
    print("="*80)
    print("mixtral-ot.py中的计算是 **混合CPU/GPU模式**:")
    print("📦 数据存储: GPU (避免传输开销)")
    print("🧮 核心计算: CPU (POT库限制)")
    print("💾 结果保存: CPU")
    print()
    print("这种模式在当前POT库的限制下是合理的选择！")
