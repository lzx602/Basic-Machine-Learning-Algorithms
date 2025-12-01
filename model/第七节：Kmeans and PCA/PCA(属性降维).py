import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat

data = loadmat('E:\AI\机器学习\model\data_sets\ex7data1.mat')
# print(data.keys())
X = data['X']  # 二维度数据，俩个特征值X1,X2,维度为：（50*2）
df=pd.DataFrame(X)  # 打印前5行数据
print(df.head(6),'\n')
# 看一下每个点的分布情况
def plot_pic(X):
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c='b', s=150)
    pass

plot_pic(X)
plt.show()

# 数据预处理，归一化操作
def data_normalization(X):
    X_rows, X_colums = X.shape
    for i in range(X_colums):
        X_means = np.sum(X[:, i]) / X_rows  # 先求出第i个特征值的平均值
        X_molecule = X[:, i] - X_means  # 分子（此特征值下的每行与其平均值的差值）
        X_denominator = np.max(X[:, i]) - np.min(X[:, i])  # 分母，标准差化，其实就是此特征值中最大值减去最小值
        X_normalize = X_molecule / X_denominator  # 进行归一化
        X[:, i] = X_normalize

data_normalization(X)
print(df.head(6),'\n')

# 计算协方差矩阵与其特征向量
def convariance_matrix(X):
    sigmoide = (X.T @ X) * (1 / X.shape[0])  #利用矩阵的性质直接用合并的大矩阵求,shape0为行数，shape1为列数，@为矩阵中的乘法
    U, S, V = np.linalg.svd(sigmoide)  # 利用奇异值求值分解,U代表所求的特征向量，S是一个对角矩阵，在求偏差率会派上用场
    return U, S

# 获取新特征Z
def get_new_Character(X, U, k):
    U_reduce = U[:, :k]
    Z = U_reduce.T @ X.T  # 维度为：（1*50）
    return Z

# 将数据进行近似恢复
def return_X(U, Z, k):
    return (U[:, :k] @ Z).T

data_normalization(X)
U,S = convariance_matrix(X)
Z = get_new_Character(X,U,1)
print(Z)
X_approx = return_X(U,Z,1)
plot_pic(X)
plt.plot(X_approx[:,0],X_approx[:,1],c='r')
plt.show()