"""
手写逻辑回归模型实现
使用 PyTorch 实现完整的逻辑回归，包括训练和评估
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class LogisticRegressionModel(nn.Module):
    """手写逻辑回归模型"""

    def __init__(self, input_dim):
        """
        初始化逻辑回归模型

        参数:
            input_dim (int): 输入特征维度
        """
        super(LogisticRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)
        self.sigmoid = nn.Sigmoid()

        # 手动初始化权重（仿照手写实现）
        nn.init.normal_(self.linear.weight, mean=0, std=0.01)
        nn.init.constant_(self.linear.bias, 0)

    def forward(self, x):
        """
        前向传播

        参数:
            x (torch.Tensor): 输入特征

        返回:
            torch.Tensor: 预测概率 (0-1之间)
        """
        linear_output = self.linear(x)
        probabilities = self.sigmoid(linear_output)
        return probabilities

    def predict(self, x, threshold=0.5):
        """
        预测类别

        参数:
            x (torch.Tensor): 输入特征
            threshold (float): 分类阈值，默认0.5

        返回:
            torch.Tensor: 预测类别 (0或1)
        """
        with torch.no_grad():
            probabilities = self.forward(x)
            predictions = (probabilities >= threshold).float()
            return predictions


def create_dataset(n_samples=1000, n_features=10, random_state=42):
    """
    创建二分类数据集

    参数:
        n_samples (int): 样本数量
        n_features (int): 特征数量
        random_state (int): 随机种子

    返回:
        tuple: (X_train, X_test, y_train, y_test)
    """
    print(f"Creating dataset: {n_samples} samples, {n_features} features")

    # 使用 sklearn 生成二分类数据
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=8,
        n_redundant=2,
        n_clusters_per_class=1,
        random_state=random_state
    )

    # 转换为 PyTorch 张量
    X = torch.FloatTensor(X)
    y = torch.FloatTensor(y).reshape(-1, 1)

    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    print(f"Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


def train_model(model, X_train, y_train, X_test, y_test,
                learning_rate=0.01, epochs=1000, print_interval=100):
    """
    训练逻辑回归模型

    参数:
        model (LogisticRegressionModel): 逻辑回归模型
        X_train (torch.Tensor): 训练特征
        y_train (torch.Tensor): 训练标签
        X_test (torch.Tensor): 测试特征
        y_test (torch.Tensor): 测试标签
        learning_rate (float): 学习率
        epochs (int): 训练轮数
        print_interval (int): 打印间隔

    返回:
        dict: 训练历史记录
    """
    print(f"\nStarting model training...")
    print(f"Learning rate: {learning_rate}, Epochs: {epochs}")

    # 定义损失函数和优化器
    criterion = nn.BCELoss()  # 二分类交叉熵损失
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

    # 记录训练过程
    history = {
        'train_loss': [],
        'test_loss': [],
        'train_acc': [],
        'test_acc': []
    }

    for epoch in range(epochs):
        # 训练模式
        model.train()

        # 前向传播
        train_outputs = model(X_train)
        train_loss = criterion(train_outputs, y_train)

        # 反向传播和优化
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        # 评估模式
        model.eval()
        with torch.no_grad():
            # 训练集评估
            train_predictions = model.predict(X_train)
            train_accuracy = (train_predictions == y_train).float().mean()

            # 测试集评估
            test_outputs = model(X_test)
            test_loss = criterion(test_outputs, y_test)
            test_predictions = model.predict(X_test)
            test_accuracy = (test_predictions == y_test).float().mean()

        # 记录历史
        history['train_loss'].append(train_loss.item())
        history['test_loss'].append(test_loss.item())
        history['train_acc'].append(train_accuracy.item())
        history['test_acc'].append(test_accuracy.item())

        # 打印进度
        if (epoch + 1) % print_interval == 0:
            print(f"Epoch [{epoch+1}/{epochs}], "
                  f"Train Loss: {train_loss.item():.4f}, "
                  f"Test Loss: {test_loss.item():.4f}, "
                  f"Train Acc: {train_accuracy.item():.4f}, "
                  f"Test Acc: {test_accuracy.item():.4f}")

    print("Training completed!")
    return history


def evaluate_model(model, X_test, y_test):
    """
    评估模型性能

    参数:
        model (LogisticRegressionModel): 训练好的模型
        X_test (torch.Tensor): 测试特征
        y_test (torch.Tensor): 测试标签

    返回:
        dict: 评估指标
    """
    print("\nEvaluating model performance...")

    model.eval()
    with torch.no_grad():
        # 获取预测
        y_pred_proba = model(X_test)
        y_pred = model.predict(X_test)

        # 转换为 numpy 数组用于 sklearn 指标计算
        y_test_np = y_test.numpy().flatten()
        y_pred_np = y_pred.numpy().flatten()

        # 计算各项指标
        accuracy = accuracy_score(y_test_np, y_pred_np)
        precision = precision_score(y_test_np, y_pred_np, zero_division=0)
        recall = recall_score(y_test_np, y_pred_np, zero_division=0)
        f1 = f1_score(y_test_np, y_pred_np, zero_division=0)

        # 打印权重和偏置
        print("Model parameters:")
        print(f"  Weights (w): {model.linear.weight.data.numpy().flatten()[:5]}...")  # 只显示前5个
        print(f"  Bias (b): {model.linear.bias.data.item():.4f}")

        print("\nPerformance metrics:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1 Score: {f1:.4f}")

        # 返回指标字典
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

        return metrics


def plot_training_history(history, save_path=None):
    """
    Plot training history charts

    Parameters:
        history (dict): Training history records
        save_path (str, optional): Path to save the figure. If None, display the plot.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 绘制损失曲线
    axes[0].plot(history['train_loss'], label='Training Loss', alpha=0.8)
    axes[0].plot(history['test_loss'], label='Test Loss', alpha=0.8)
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Test Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 绘制准确率曲线
    axes[1].plot(history['train_acc'], label='Training Accuracy', alpha=0.8)
    axes[1].plot(history['test_acc'], label='Test Accuracy', alpha=0.8)
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Test Accuracy Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure if save_path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to: {save_path}")
        plt.close()  # Close the figure to free memory
        return  # Skip showing if saving

    plt.show()


def main():
    """主函数：运行完整的逻辑回归示例"""
    print("=" * 60)
    print("Manual Logistic Regression Model Implementation")
    print("=" * 60)

    # 设置随机种子以保证可重复性
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Create dataset
    print("\n[Step 1] Creating dataset")
    X_train, X_test, y_train, y_test = create_dataset(
        n_samples=1000,
        n_features=10,
        random_state=42
    )

    # 2. Create model
    print("\n[Step 2] Initializing logistic regression model")
    input_dim = X_train.shape[1]
    model = LogisticRegressionModel(input_dim)
    print(f"Model structure: {model}")
    print(f"Input dimension: {input_dim}")
    print(f"Number of trainable parameters: {sum(p.numel() for p in model.parameters())}")

    # 3. Train model
    print("\n[Step 3] Training model")
    history = train_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        learning_rate=0.1,  # 较大的学习率，因为数据是标准化的
        epochs=500,
        print_interval=50
    )

    # 4. Evaluate model
    print("\n[Step 4] Evaluating model")
    metrics = evaluate_model(model, X_test, y_test)

    # 5. Plot training curves (if matplotlib is installed)
    try:
        print("\n[Step 5] Plotting training curves")
        #plot_training_history(history, save_path="training_curves.png")
        # 改为：
        plot_training_history(history)  # 不传save_path参数，将显示窗口
    except Exception as e:
        print(f"Cannot plot charts: {e}")
        print("Please ensure matplotlib is installed: uv add matplotlib")

    print("\n" + "=" * 60)
    print("Logistic regression model implementation completed!")
    print("=" * 60)

    return model, history, metrics


if __name__ == "__main__":
    # 运行主函数
    model, history, metrics = main()

    # Save model
    torch.save(model.state_dict(), 'logistic_regression_model.pth')
    print("Model saved to: logistic_regression_model.pth")

    # Save training history
    import pickle
    with open('training_history.pkl', 'wb') as f:
        pickle.dump(history, f)
    print("Training history saved to: training_history.pkl")