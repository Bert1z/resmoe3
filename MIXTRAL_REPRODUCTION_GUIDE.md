# Mixtral ResMoE 复现指南

这是ResMoE论文中Mixtral部分的完整复现指南。

## 环境要求

### 必要的Python包
```bash
pip install torch transformers datasets tqdm
pip install POT  # Python Optimal Transport库
pip install scikit-learn
```

### 硬件要求
- 需要足够的GPU内存来加载Mixtral-8x7B模型（建议至少80GB显存）
- 如果显存不足，可以考虑使用量化版本或模型并行

## 复现步骤

### 1. 环境设置和依赖安装
```bash
cd /Users/liuyunbo/python_code/resmoe3/ResMoE/mixtral
pip install -r requirements.txt  # 如果有requirements.txt文件
```

### 2. 提取专家权重
首先需要提取Mixtral模型中每层专家的权重：

```bash
python extract_weights.py
```

这会：
- 加载Mixtral-8x7B-v0.1模型
- 提取32层中每层8个专家的权重
- 将权重保存到`wd_layer/`目录下

**预期输出：**
- `wd_layer/layer-0.pt` 到 `wd_layer/layer-31.pt`
- 每个文件包含该层8个专家的权重矩阵

### 3. 运行最优传输算法计算重心
使用bash脚本运行最优传输计算：

```bash
chmod +x run-ot.sh
./run-ot.sh
```

或者手动运行：
```bash
mkdir -p extract_saved-0

# 对层8-31运行最优传输算法
for i in {8..31}; do
    python mixtral-ot.py --layer $i --q 0
done
```

这会：
- 为每层计算专家权重的最优传输重心
- 生成变换矩阵T用于权重排列
- 保存结果到`extract_saved-0/`目录

**预期输出：**
- `extract_saved-0/wd-layer{i}-ot.pt`：重心权重
- `extract_saved-0/T-layer{i}-ot.pt`：变换矩阵

### 4. 执行零样本评估
运行主要的评估脚本：

```bash
python mixtral.py --k 24 --s 0.75
```

参数说明：
- `--k 24`：对top-24层执行ResMoE方法（即层8-31）
- `--s 0.75`：稀疏性为75%

这会：
- 加载原始Mixtral模型
- 应用ResMoE压缩到指定层
- 在多个数据集上评估性能：
  - WikiText-103（困惑度）
  - WinoGrande（常识推理）
  - PIQA（物理常识）
  - LAMBADA（语言建模）

**预期输出：**
```
Layer-8
Layer-9
...
Layer-31
wino-k24sparse0.75: 0.xxxx
piqa-k24sparse0.75: 0.xxxx
wiki-k24sparse0.75: xx.xx
lamb-k24sparse0.75: 0.xxxx
```

### 5. 尝试不同参数
可以尝试不同的k值和稀疏性：

```bash
# 不同的层数
python mixtral.py --k 16 --s 0.75  # 对top-16层
python mixtral.py --k 32 --s 0.75  # 对所有层

# 不同的稀疏性
python mixtral.py --k 24 --s 0.5   # 50%稀疏性
python mixtral.py --k 24 --s 0.9   # 90%稀疏性
```

## 文件结构说明

```
mixtral/
├── extract_weights.py          # 提取专家权重脚本
├── mixtral-ot.py              # 最优传输算法
├── mixtral.py                 # 主评估脚本
├── run-ot.sh                  # 批量运行OT算法
├── utils.py                   # 评估工具函数
├── wb.py                      # 最优传输相关函数
├── data/utils.py             # 数据处理工具
├── resmoe_mixtral/           # Mixtral模型实现
├── wd_layer/                 # 专家权重保存目录
└── extract_saved-0/          # 重心和变换矩阵保存目录
```

## 常见问题

### 1. 内存不足
如果遇到GPU内存不足：
- 减少batch_size
- 使用CPU进行部分计算
- 考虑使用量化版本的模型

### 2. 模型下载问题
如果无法下载Mixtral模型：
- 检查网络连接
- 确保有足够的磁盘空间（约100GB）
- 可以手动下载模型文件

### 3. 依赖包问题
如果遇到导入错误：
```bash
pip install POT scikit-learn torch transformers datasets tqdm
```

## 预期结果

根据论文，ResMoE方法应该能够：
- 在保持相近性能的同时显著减少模型参数
- 在不同稀疏性设置下展现性能-效率权衡
- 在多个下游任务上保持竞争力

具体的性能指标请参考原论文中的实验结果表格。

## 注意事项

1. **计算时间**：完整的实验可能需要数小时到数天，取决于硬件配置
2. **存储空间**：需要约200GB空间存储模型和中间结果
3. **随机性**：某些结果可能因随机种子而略有不同
4. **版本兼容性**：确保使用兼容的Python和PyTorch版本

如果遇到问题，请检查日志输出并参考错误信息进行调试。
