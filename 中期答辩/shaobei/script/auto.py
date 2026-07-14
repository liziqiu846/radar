import argparse
import joblib
import numpy as np
import os
import pandas as pd
import seaborn as sns
import keras
from keras import Model
from keras.src import layers
from keras.src.callbacks import EarlyStopping, ModelCheckpoint
from keras.src.layers import Conv1D, MaxPooling1D, GlobalAveragePooling1D, Dropout, Flatten
from keras.src.saving.saving_api import save_model
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.preprocessing import StandardScaler

# 定义目录
MODEL_SAVE_DIR = "../models/"
PREPROCESSOR_DIR = "../preprocessors/"
PREDICT_DIR = "../predict/"
DATA_SET_DIR = "../data set/"

# 确保目录存在
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(PREPROCESSOR_DIR, exist_ok=True)
os.makedirs(PREDICT_DIR, exist_ok=True)
os.makedirs(DATA_SET_DIR, exist_ok=True)

liquid_class = ["liquor10", "liquor20", "liquor30", "liquor40", "liquor50", "liquor60", "water"]


def preprocess_data(raw_data_dir):
    X_list = []
    y_list = []

    print("Start preprocessing...")
    for lc in range(7):  # 7种液体类别
        for i in range(21):  # 每种液体有21组数据
            try:
                # 建议加上 try-except 以防某个文件不存在导致程序崩溃
                routine = os.path.join(raw_data_dir, liquid_class[lc] + "_" + str(i), "RadarIfxAvian_00", "radar.npy")
                if not os.path.exists(routine):
                    print(f"Warning: File not found {routine}")
                    continue

                load_npy = np.load(routine)  # 导入数组数据

                # 注意：请确认 axis=2 是否正确，如果 load_npy 是 (Frame, Chirp, Sample)
                # 且你要对 Sample求均值，则 axis=2。
                avg_npy = np.mean(load_npy, axis=2)

                # 注意：如果 avg_npy 变成了 2D (Frame, Chirp)，swapaxes(1,2) 会报错。
                # 假设你的数据维度逻辑是你确认过的，这里只修复长度不一致问题。
                swapped_npy = np.swapaxes(avg_npy, 1, 2)

                fft_npy = np.abs(np.fft.fft(swapped_npy, axis=1))

                X_list.append(fft_npy)

                # --- 修复核心代码 ---
                # 根据当前 fft_npy 的实际行数添加标签
                current_samples = fft_npy.shape[0]
                y_list.extend([lc] * current_samples)
                # ------------------

            except Exception as e:
                print(f"Error processing {liquid_class[lc]}_{i}: {e}")

    # 将所有数据合并为一个文件
    X = np.concatenate(X_list, axis=0)
    y = np.array(y_list).reshape(-1, 1)

    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    # 再次检查长度是否一致
    if len(X) != len(y):
        raise ValueError(f"Data length mismatch! X: {len(X)}, y: {len(y)}")

    # 划分训练集与数据集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

    np.save(os.path.join(DATA_SET_DIR, 'X_train.npy'), X_train)
    np.save(os.path.join(DATA_SET_DIR, 'X_test.npy'), X_test)
    np.save(os.path.join(DATA_SET_DIR, 'y_train.npy'), y_train)
    np.save(os.path.join(DATA_SET_DIR, 'y_test.npy'), y_test)

    print("Data preprocessing completed.")

def build_enhanced_1dcnn(input_shape=(64, 3), num_classes=7):
    # 输入层
    inputs = layers.Input(shape=input_shape)

    # ----------------- 多尺度特征提取 -----------------
    # 分支1 (聚焦短期特征)
    br1 = layers.Conv1D(64, 3, padding='same', activation=None)(inputs)
    br1 = layers.BatchNormalization()(br1)
    br1 = layers.Activation('swish')(br1)

    # 分支2 (捕捉中期特征)
    br2 = layers.Conv1D(64, 5, dilation_rate=2, padding='same')(inputs)
    br2 = layers.BatchNormalization()(br2)
    br2 = layers.Activation('swish')(br2)

    # 分支3 (空洞卷积扩大感受野)
    br3 = layers.Conv1D(64, 3, dilation_rate=3, padding='same')(inputs)
    br3 = layers.BatchNormalization()(br3)
    br3 = layers.Activation('swish')(br3)

    # 分支融合
    merged = layers.concatenate([br1, br2, br3], axis=-1)

    # ----------------- 深度特征提取模块 -----------------
    # 残差模块
    x = layers.Conv1D(128, 3, padding='same')(merged)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('swish')(x)
    x = layers.Dropout(0.3)(x)

    # 跳跃连接
    shortcut = layers.Conv1D(128, 1)(merged)
    x = layers.add([x, shortcut])
    x = layers.Activation('relu')(x)

    # ----------------- 注意力模块 -----------------
    # 通道注意力
    attention = layers.GlobalAveragePooling1D()(x)
    attention = layers.Dense(64, activation='swish')(attention)
    attention = layers.Dense(128, activation='sigmoid')(attention)
    x = layers.multiply([x, attention])

    # 空间注意力
    spatial_att = layers.Conv1D(1, 7, padding='same', activation='sigmoid')(x)
    x = layers.multiply([x, spatial_att])

    # ----------------- 分类模块 -----------------
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(256, activation='swish', kernel_regularizer='l2')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    # 构建模型
    model = Model(inputs, outputs)

    return model

def train_and_predict():
    # 导入数据
    X_train = np.load(os.path.join(DATA_SET_DIR, "X_train.npy"))
    X_test = np.load(os.path.join(DATA_SET_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(DATA_SET_DIR, "y_train.npy"))
    y_test = np.load(os.path.join(DATA_SET_DIR, "y_test.npy"))
    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)

    # ---------------------------- 数据预处理 ----------------------------
    # 创建标准化器并拟合训练数据
    scaler = StandardScaler()
    # 重塑为 (样本数*时间步长, 特征数) 进行标准化
    X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
    scaler.fit(X_train_reshaped)

    # 保存标准化器
    joblib.dump(scaler, os.path.join(PREPROCESSOR_DIR, 'scaler.pkl'))

    # 应用标准化
    def apply_scaling(data):
        """标准化处理函数"""
        original_shape = data.shape
        scaled = scaler.transform(data.reshape(-1, original_shape[-1]))
        return scaled.reshape(original_shape)

    X_train_scaled = apply_scaling(X_train)
    X_test_scaled = apply_scaling(X_test)
    X_total = np.concatenate([X_train_scaled, X_test_scaled], axis=0)

    # 初始化模型
    model = build_enhanced_1dcnn()

    # 模型编译
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',  # 直接接受整数标签
        metrics=['accuracy']
    )

    # 模型训练
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, verbose=1),
        ModelCheckpoint(
            filepath=os.path.join(MODEL_SAVE_DIR, 'best_1d_cnn.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    history = model.fit(
        X_train_scaled, y_train,
        epochs=220,
        batch_size=32,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )
    # ---------------------------- 新增：可视化训练过程 ----------------------------
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))

    # 绘制准确率曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    # 绘制损失曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')

    plt.show()  # 这会弹出一个窗口显示曲线，关闭后才会继续执行后面的混淆矩阵
    # ------------------------------------------------------------------------

    # ... 下面是 y_pred = model.predict ...
    # ---------------------------- 混淆矩阵可视化 ----------------------------
    y_pred = model.predict(X_total)
    y_pred = np.argmax(y_pred, axis=1)
    y_test_flat = y.reshape(-1)

    cm = confusion_matrix(y_test_flat, y_pred)
    print(cm)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', annot_kws={"size": 18},
                xticklabels=liquid_class, yticklabels=liquid_class)
    plt.xlabel("Predicted", fontsize=18)
    plt.ylabel("True", fontsize=18)
    plt.title("Confusion Matrix", fontsize=20)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.show()

    np.save(os.path.join(PREDICT_DIR, "7totalpred.npy"), y_pred)
    np.save(os.path.join(PREDICT_DIR, "7totaltest.npy"), y_test_flat)

    print("Training and prediction completed.")

def evaluate_results():
    y_test = np.load(os.path.join(PREDICT_DIR, "7totaltest.npy"))
    y_pred = np.load(os.path.join(PREDICT_DIR, "7totalpred.npy"))

    cm = confusion_matrix(y_test, y_pred, labels=range(7))

    class_recall = []
    for i in range(7):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP  # 漏检数
        recall = TP / (TP + FN) if (TP + FN) != 0 else 0
        class_recall.append(recall)

    print("Class Recall:", class_recall)
    print(classification_report(y_test, y_pred, target_names=liquid_class))

    print("Evaluation completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merged script for data preprocessing, training, and evaluation.")
    parser.add_argument("--raw_data_dir", type=str, required=True, help="Directory containing the raw data files.")
    args = parser.parse_args()

    preprocess_data(args.raw_data_dir)
    train_and_predict()
    evaluate_results()