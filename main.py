"""
主入口文件：运行逻辑回归模型演示
"""

import sys
import os

# 添加当前目录到路径，确保可以导入模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    """主函数：运行逻辑回归演示"""
    print("=" * 60)
    print("Logistic Regression Project Main Entry")
    print("=" * 60)
    print("\nOptions:")
    print("1. Run complete logistic regression demo")
    print("2. View model code")
    print("3. Test model inference")
    print("4. Exit")

    try:
        choice = input("\nPlease choose (1-4): ").strip()

        if choice == "1":
            # 运行完整的逻辑回归演示
            print("\nRunning logistic regression demo...")
            try:
                from logistic_regression import main as lr_main
                lr_main()
            except ImportError as e:
                print(f"Import error: {e}")
                print("Please ensure all dependencies are installed: uv add torch scikit-learn matplotlib")
            except Exception as e:
                print(f"Runtime error: {e}")

        elif choice == "2":
            # 显示模型代码
            print("\nLogistic Regression Model Code:")
            print("=" * 40)
            try:
                with open('logistic_regression.py', 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    # 显示前50行
                    for i, line in enumerate(lines[:50], 1):
                        print(f"{i:3d}: {line.rstrip()}")
                    if len(lines) > 50:
                        print(f"... 还有 {len(lines) - 50} 行")
            except FileNotFoundError:
                print("File not found: logistic_regression.py")

        elif choice == "3":
            # 测试模型推理
            print("\nTesting model inference...")
            try:
                import torch
                from logistic_regression import LogisticRegressionModel

                # 创建一个简单的测试模型
                model = LogisticRegressionModel(input_dim=5)

                # 生成随机测试数据
                test_data = torch.randn(3, 5)
                predictions = model.predict(test_data)

                print(f"测试数据形状: {test_data.shape}")
                print(f"预测结果: {predictions.flatten()}")

                # 测试前向传播
                probabilities = model(test_data)
                print(f"预测概率: {probabilities.flatten()}")

            except Exception as e:
                print(f"Test error: {e}")

        elif choice == "4":
            print("Goodbye!")
            sys.exit(0)

        else:
            print("Invalid choice, please enter 1-4")

    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    main()
