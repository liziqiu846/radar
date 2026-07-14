import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

liquid_class = ["empty","water","nacl3","kcl1","liquor52","coke","pepsi"]
X_list = []
y_list = []

for lc in range(7): # 7种液体类别
    for i in range(10): # 每种液体有十组数据
        routine = "../raw raw data/" + liquid_class[lc] + "_" + str(i) + "/RadarIfxAvian_00/radar.npy" # 数据存储路径
        load_npy = np.load(routine) # 导入数组数据
        avg_npy = np.mean(load_npy,axis = 2) # 将第三维（每帧啁啾数）进行平均化处理，消去
        swapped_npy = np.swapaxes(avg_npy,1,2) # 调换第二维与第三维的位置
        fft_npy = np.abs(np.fft.fft(swapped_npy,axis=1))
        X_list.append(fft_npy)
        for j in range(12):
            y_list.append(lc)

# 将所有数据合并为一个文件
X = np.concatenate(X_list,axis=0)
y = np.array(y_list).reshape(-1,1)

# 标准化处理
# scaler = StandardScaler()
# X_train_reshaped = X.reshape(-1,3)
# X_train_scaled = scaler.fit_transform(X_train_reshaped)
# X_train_scaled = X_train_scaled.reshape(1320,64,3)

# 划分训练集与数据集
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2,shuffle = True,random_state = 42)
# X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2,shuffle = True,random_state = 42)
np.save('../data set/X_train.npy',X_train)
np.save('../data set/X_test.npy',X_test)
np.save('../data set/y_train.npy',y_train)
np.save('../data set/y_test.npy',y_test)

# load_npy = np.load("../raw raw data/coke_0/RadarIfxAvian_00/radar.npy")
# avg_npy = np.mean(load_npy,axis = 2)
# print(avg_npy.shape)
#
# data_frame = avg_npy[0,0,:]
# plt.plot(data_frame)
# plt.show()

# fft_data_frame = np.abs(np.fft.fft(data_frame))
# print(type(fft_data_frame))
# print(fft_data_frame)
# plt.plot(fft_data_frame)
# plt.show()