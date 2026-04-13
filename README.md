# 手写逻辑回归模型项目

这是一个使用 PyTorch 从头开始实现的逻辑回归模型项目，使用 UV 进行 Python 包管理。

## 项目概述

- **技术栈**: Python 3.14 + PyTorch + scikit-learn + matplotlib
- **项目类型**: 机器学习/深度学习基础模型
- **实现内容**: 完整的逻辑回归模型，包括训练、评估和可视化

## 快速开始

### 1. 安装依赖
项目使用 UV 进行包管理，已配置好所有依赖：

```bash
# 使用 UV 安装所有依赖
uv sync
```

### 2. 运行项目

#### 方法一：运行交互式主程序
```bash
python main.py
```

然后选择选项 `1` 运行完整的逻辑回归演示。

#### 方法二：直接运行逻辑回归脚本
```bash
python logistic_regression.py
```

#### 方法三：在 Python 中导入使用
```python
from logistic_regression import LogisticRegressionModel, create_dataset, train_model

# 创建数据集
X_train, X_test, y_train, y_test = create_dataset()

# 创建模型
model = LogisticRegressionModel(input_dim=X_train.shape[1])

# 训练模型
history = train_model(model, X_train, y_train, X_test, y_test)
```

## 项目结构

```
.
├── pyproject.toml          # 项目配置和依赖
├── main.py                 # 主入口文件（交互式菜单）
├── logistic_regression.py  # 逻辑回归模型实现
├── .python-version        # Python 版本指定
├── .gitignore             # Git 忽略文件
└── README.md              # 项目说明
```

## 逻辑回归模型实现

### 模型特点
1. **纯手写实现**: 使用 PyTorch 张量和自动微分，但结构简单透明
2. **完整流程**: 数据生成 → 模型定义 → 训练 → 评估 → 可视化
3. **性能指标**: 准确率、精确率、召回率、F1分数
4. **训练可视化**: 损失曲线和准确率曲线

### 核心类说明

#### `LogisticRegressionModel`
- `__init__(self, input_dim)`: 初始化模型参数
- `forward(self, x)`: 前向传播计算
- `predict(self, x, threshold=0.5)`: 预测类别

#### 主要函数
- `create_dataset()`: 创建二分类数据集
- `train_model()`: 训练模型并记录历史
- `evaluate_model()`: 评估模型性能
- `plot_training_history()`: 可视化训练过程

## 依赖说明

| 包名 | 版本 | 用途 |
|------|------|------|
| torch | >=2.11.0 | 深度学习框架（CPU版本） |
| scikit-learn | >=1.8.0 | 数据生成和评估指标 |
| matplotlib | >=3.10.8 | 训练过程可视化 |
| numpy | >=2.4.4 | 数值计算 |

## 运行示例输出

运行完整的演示将输出：

1. **数据集信息**: 样本数量、特征维度
2. **模型结构**: 参数数量、输入维度
3. **训练过程**: 每50轮打印一次损失和准确率
4. **评估结果**: 准确率、精确率、召回率、F1分数
5. **模型参数**: 学习到的权重和偏置
6. **可视化**: 损失曲线和准确率曲线（如果支持GUI）

## 扩展和修改

### 修改模型参数
在 `logistic_regression.py` 的 `main()` 函数中修改：
```python
# 修改数据集大小
X_train, X_test, y_train, y_test = create_dataset(
    n_samples=2000,      # 更多样本
    n_features=20,       # 更多特征
    random_state=42
)

# 修改训练参数
history = train_model(
    learning_rate=0.05,  # 调整学习率
    epochs=1000,         # 更多训练轮数
    print_interval=100   # 打印间隔
)
```

### 添加新功能
1. **正则化**: 在损失函数中添加 L1/L2 正则化
2. **多分类**: 扩展为 softmax 回归
3. **批量训练**: 实现 mini-batch 梯度下降
4. **早停机制**: 添加验证集早停

## 常见问题

### Q: 运行时出现 "ModuleNotFoundError"
A: 确保已安装所有依赖：`uv sync`

### Q: 如何只安装 PyTorch（不安装其他依赖）？
A: 修改 `pyproject.toml`，只保留 `torch` 依赖，然后运行 `uv sync`

### Q: 训练过程太慢怎么办？
A: 减少数据集大小或训练轮数：
```python
# 在 logistic_regression.py 中修改
X_train, X_test, y_train, y_test = create_dataset(n_samples=500)
history = train_model(epochs=200)
```

### Q: 如何保存和加载模型？
```python
# 保存模型
torch.save(model.state_dict(), 'model.pth')

# 加载模型
model = LogisticRegressionModel(input_dim=10)
model.load_state_dict(torch.load('model.pth'))
```

## 学习资源

- [PyTorch 官方教程](https://pytorch.org/tutorials/)
- [逻辑回归数学原理](https://en.wikipedia.org/wiki/Logistic_regression)
- [UV 包管理工具](https://docs.astral.sh/uv/)

## 许可证

本项目仅供学习使用，遵循 MIT 许可证。

---

**开始使用**:
```bash
python main.py
选择选项 1 运行完整演示
```
