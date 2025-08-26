#!/usr/bin/env python3
"""
Mixtral ResMoE 复现的快速启动脚本
"""

import os
import subprocess
import sys
import time

def run_command(cmd, description):
    """运行命令并显示进度"""
    print(f"\n{'='*50}")
    print(f"正在执行: {description}")
    print(f"命令: {cmd}")
    print(f"{'='*50}")
    
    start_time = time.time()
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    end_time = time.time()
    
    print(f"执行时间: {end_time - start_time:.2f}秒")
    
    if result.returncode != 0:
        print(f"错误: {result.stderr}")
        return False
    else:
        print("执行成功!")
        if result.stdout:
            print(f"输出: {result.stdout}")
        return True

def main():
    """主函数"""
    print("Mixtral ResMoE 复现脚本")
    print("该脚本将自动执行完整的复现流程")
    
    # 检查目录
    if not os.path.exists('mixtral.py'):
        print("错误: 请在mixtral目录下运行此脚本")
        sys.exit(1)
    
    # 步骤1: 检查依赖
    print("\n步骤1: 检查Python依赖...")
    try:
        import torch
        import transformers
        import datasets
        import ot
        import sklearn
        print("✓ 所有必要的包都已安装")
    except ImportError as e:
        print(f"✗ 缺少依赖包: {e}")
        print("请运行: pip install -r requirements.txt")
        sys.exit(1)
    
    # 步骤2: 提取专家权重
    print("\n步骤2: 提取专家权重...")
    if not os.path.exists('wd_layer'):
        if not run_command("python extract_weights.py", "提取Mixtral专家权重"):
            print("专家权重提取失败!")
            sys.exit(1)
    else:
        print("wd_layer目录已存在，跳过权重提取")
    
    # 步骤3: 运行最优传输算法
    print("\n步骤3: 运行最优传输算法...")
    if not os.path.exists('extract_saved-0'):
        os.makedirs('extract_saved-0', exist_ok=True)
        
        # 运行OT算法 (这里只运行几层作为示例)
        layers_to_process = [28, 29, 30, 31]  # 后4层作为示例
        for layer in layers_to_process:
            cmd = f"python mixtral-ot.py --layer {layer} --q 0"
            if not run_command(cmd, f"处理第{layer}层的最优传输"):
                print(f"第{layer}层处理失败!")
                continue
    else:
        print("extract_saved-0目录已存在，跳过OT计算")
    
    # 步骤4: 运行评估
    print("\n步骤4: 运行模型评估...")
    
    # 使用较小的参数进行快速测试
    k = 4  # 只处理后4层
    s = 0.75  # 75%稀疏性
    
    cmd = f"python mixtral.py --k {k} --s {s}"
    if run_command(cmd, f"评估ResMoE性能 (k={k}, s={s})"):
        print("\n✓ Mixtral ResMoE复现完成!")
        print(f"已处理top-{k}层，稀疏性为{s}")
    else:
        print("\n✗ 评估失败!")
        sys.exit(1)
    
    print("\n" + "="*50)
    print("复现完成! 请检查输出结果。")
    print("如需处理更多层或调整参数，请直接运行:")
    print("python mixtral.py --k 24 --s 0.75")
    print("="*50)

if __name__ == "__main__":
    main()
