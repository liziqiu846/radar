import numpy as np
import keras
from sklearn.preprocessing import StandardScaler
import joblib  # 用于加载标准化器


def load_resources():
    """加载模型和预处理资源"""
    # 加载训练好的模型
    model = keras.models.load_model('best_1d_cnn.keras')

    # 加载标准化器
    scaler = joblib.load('raw data/scaler.pkl')

    return model, scaler


def evaluate_model(model, X_test, y_test):
    """评估模型性能"""
    # 评估测试集
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f'\nTest Accuracy: {test_acc:.4f}')
    print(f'Test Loss:    {test_loss:.4f}')

    # 示例预测
    sample = X_test[0:1]  # 取第一个测试样本
    pred_prob = model.predict(sample)
    pred_class = np.argmax(pred_prob)
    print(f'\nSample Prediction: Class {pred_class}')


def preprocess_data(scaler, X_raw):
    """应用预处理流程"""
    # 重塑并标准化数据
    original_shape = X_raw.shape
    X_reshaped = X_raw.reshape(-1, original_shape[-1])
    X_scaled = scaler.transform(X_reshaped)
    return X_scaled.reshape(original_shape)


if __name__ == "__main__":
    # 1. 加载资源和预处理参数
    model, scaler = load_resources()

    # 2. 加载测试数据（根据实际数据加载方式调整）
    # 假设原始测试数据形状为 (N, 64, 3)
    X_test_raw = np.load('raw data/processed/X_test.npy')
    y_test = np.load('raw data/processed/y_test.npy')

    # 3. 预处理测试数据
    X_test = preprocess_data(scaler, X_test_raw)

    # 4. 执行评估
    evaluate_model(model, X_test, y_test)