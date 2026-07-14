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
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.preprocessing import StandardScaler

MODEL_SAVE_DIR = "../models/"
PREPROCESSOR_DIR = "../preprocessors/"

# 导入数据
X_train = np.load("../data set/X_train.npy")
X_test = np.load("../data set/X_test.npy")
y_train = np.load("../data set/y_train.npy")
y_test = np.load("../data set/y_test.npy")
X = np.concatenate([X_train,X_test],axis=0)
y = np.concatenate([y_train,y_test],axis=0)

# ---------------------------- 数据预处理 ----------------------------
# 创建标准化器并拟合训练数据
scaler = StandardScaler()
# 重塑为 (样本数*时间步长, 特征数) 进行标准化
X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
scaler.fit(X_train_reshaped)

# 应用标准化
def apply_scaling(data):
    """标准化处理函数"""
    original_shape = data.shape
    scaled = scaler.transform(data.reshape(-1, original_shape[-1]))
    return scaled.reshape(original_shape)

X_train_scaled = apply_scaling(X_train)
X_test_scaled = apply_scaling(X_test)
X_total = np.concatenate([X_train_scaled,X_test_scaled],axis=0)


def build_enhanced_1dcnn(input_shape=(64, 3), num_classes=15):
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
    # 残差模块1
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


# 初始化模型
# main = create_multiclass_cnn((64,3),11)
model = build_enhanced_1dcnn()

# 模型编译
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss='sparse_categorical_crossentropy',  # 直接接受整数标签
    metrics=['accuracy']
)

os.makedirs(MODEL_SAVE_DIR,exist_ok=True)
os.makedirs(PREPROCESSOR_DIR,exist_ok=True)

# 模型训练
callbacks = [
    EarlyStopping(monitor='val_loss',patience=15,verbose=1),
    ModelCheckpoint(
        filepath=os.path.join(MODEL_SAVE_DIR,'best_1d_cnn.keras'),
        monitor='val_accuracy',
        save_best_only = True,
        verbose = 1
    )
]

history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1
)

# 评估测试集
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f'\nTest Accuracy: {test_acc:.4f}')
print(f'Test Loss:    {test_loss:.4f}')

# ---------------------------- 混淆矩阵可视化 ----------------------------
y_pred = model.predict(X)
y_pred = np.argmax(y_pred,axis=1)
y_test=y.reshape(-1)
liquid_class = ["kcl5_100","kcl5_150","kcl5_200","kcl5_250","kcl5_300","nacl5_100","nacl5_150","nacl5_200","nacl5_250","nacl5_300","water_100","water_150","water_200","water_250","water_300"]
print(y_test)
print(y_pred)

# cm = confusion_matrix(y_test,y_pred)
# print(cm)
#
# plt.figure(figsize=(12, 10))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', annot_kws={"size":18},xticklabels=liquid_class, yticklabels=liquid_class)
# plt.xlabel("Predicted", fontsize=18)  # 调整横轴标签字体
# plt.ylabel("True", fontsize=18)       # 调整纵轴标签字体
# plt.title("Confusion Matrix", fontsize=20)  # 调整标题字体
#
# plt.xticks(fontsize=14)               # 横轴类别字体
# plt.yticks(fontsize=14)               # 纵轴类别字体
#
# plt.show()
#
# np.save("../predict/7pred.npy", y_pred)
# np.save("../predict/7test.npy", y_test)