#这次的作业主要目的是研究偏差和方差也就是过拟合和欠拟合的关系，数据分别是水位的变化来预测大坝流出的水量，
#其实和房价预测相差不大，要说区别就是这次将X分为了三部分，分别是训练集，交叉集，测试集（X，Xval，Xtest）

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import scipy.optimize as opt

# 获取路径
data = loadmat('E:\AI\机器学习\model\data_sets\ex5data1.mat')
# print(data)
# 一共三组数据，分别是训练集，交叉集以及测试集
X, y = data['X'], data['y']  # 训练集
Xval, yval = data['Xval'], data['yval']  # 交叉集
Xtest, ytest = data['Xtest'], data['ytest']  # 测试集
# print(f"Xtest:{Xtest},ytest:{ytest}")

# 下面在头部插入一列1，方便与theta矩阵相乘从而得到常数项
X = np.insert(X, 0, 1, axis=1)  # 此处的含义是在X矩阵中的第0列插入1，axis为0时为行，1为列
Xval = np.insert(Xval, 0, 1, axis=1)
Xtest = np.insert(Xtest, 0, 1, axis=1)


# print(X)
# 查看一下矩阵维度
# print(f"X.shape:{X.shape}  Xval.shape:{Xval.shape} Xtest.shape:{Xtest.shape}")
# print(f"y.shape:{y.shape}  yval.shape:{yval.shape} ytest.shape:{ytest.shape}")

# 原始图片（数据的位置）
def plotX():
    plt.figure(figsize=(13, 6))
    plt.scatter(X[:, 1], y, label='test')
    plt.xlabel('waterHeight')
    plt.xlabel('waterover')
    plt.legend()
    # plt.show()


# plotX()


# 代价函数（erro）
def costFunc(theta, X, y, lamda):
    theta.shape = (X.shape[1], 1)
    costFront = np.square(X @ theta - y).sum()
    cost_reg = lamda * (np.square(theta)).sum()
    return (costFront + cost_reg) / (2 * len(X))


theta = np.zeros(X.shape[1])


# print(costFunc(theta,X,y,0))

# 梯度偏导公式
def gradientFunc(theta, X, y, lamda):
    theta.shape = (X.shape[1], 1)
    gradientFront = X.T @ (X @ theta - y)
    gradient_reg = lamda * theta;
    gradient_reg[0] = 0
    return (gradientFront + gradient_reg) / (1 * len(X))


# print(gradientFunc(theta,X,y,1))

# 使用优化方法自行找出优化后的theta
def trainFindMin(theta, X, y, lamda):
    result = opt.minimize(fun=costFunc, x0=theta, args=(X, y, lamda), method='TNC',
                          jac=gradientFunc)
    return result.x


# train_theta = trainFindMin(theta,X,y,0)
# print(train_theta)

# d为2时候欠拟合/高偏差的图像
def plot_theta(train_theta, X):
    train_theta.shape = (X.shape[1], 1)
    predict_num = X @ train_theta  # (12*1)
    plotX()
    plt.plot(X[:, 1:], predict_num)
    plt.show()
    return


# plot_theta(train_theta,X)
# 看一下学习曲线是欠拟合还是过拟合
def learningCurve(theta, X, y, Xval, yval, lamda):
    x_each = np.array(range(1, len(X) + 1))  # 这里加一是因为右区间是开区间，所以这里x_each存的是（1-12）
    cost_train = []
    cost_cv = []
    # theta_temp = []
    for i in x_each:
        theta_temp = trainFindMin(theta, X[:i, :], y[:i, :], lamda)  # 同样这里右边也是开区间，行一直取得是0-(i-1)
        cost_train.append(costFunc(theta_temp, X[:i, :], y[:i, :], 0))
        cost_cv.append(costFunc(theta_temp, Xval, yval, 0))
    plt.plot(x_each, cost_train, label='cost_train', c='r')
    plt.plot(x_each, cost_cv, label='cost_cv', c='b')
    plt.xlabel('nums of trainset')
    plt.ylabel('cost_erro')
    plt.legend()
    plt.show()
    # plot_theta(theta_temp,X)


# theta = np.zeros(X.shape[1])
# learningCurve(theta,X,y,Xval,yval,0) # 可以看出训练集和交叉集的误差都挺大，所以是高偏差也就是欠拟合的状态

# 下面提高d的维度，用以修正欠拟合的状态
def upDegree(X_upDegree, degree):
    for i in range(2, degree + 1):
        X_upDegree = np.insert(X_upDegree, i, np.power(X_upDegree[:, 1], i), axis=1)
    return X_upDegree


# 取得平均值和标准差
def getMeanAndStd(X):
    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0, ddof=1)
    return X_mean, X_std


# print(getMeanAndStd(X))
# 进行归一化
def normalization(X, mean, std):
    X[:, 1:] = (X[:, 1:] - mean[1:]) / std[1:]
    return X


# 高阶测验
X_degree = upDegree(X, 7)
X_mean, X_std = getMeanAndStd(X_degree)
X_normalize = normalization(X_degree, X_mean, X_std)

X_val_degree = upDegree(Xval, 7)
X_val_normalize = normalization(X_val_degree, X_mean, X_std)

X_test_degree = upDegree(Xtest, 7)
X_test_normalize = normalization(X_test_degree, X_mean, X_std)

theta = np.zeros(X_degree.shape[1])


# learningCurve(theta, X_normalize, y, X_val_normalize, yval, 100)  # 在这里可以调节lamda的值来看学习曲线图像的状态
# print(X_normalize)


# plotUpdate(theta,X_normalize,y,1)

# 下面试验10个lamda,看看哪一个最贴合
def diffLamda(theta, X_normalize, y, X_val_normalize, yval):
    lamda_list = []
    cost_train_lamda = []
    cost_val_lamda = []
    sum1 = 0.01;
    for i in range(1, 11):
        lamda_list.append(sum1)
        sum1 *= 2

    for i in lamda_list:
        theta_lamda_i = trainFindMin(theta, X_normalize, y, i)
        cost_train_lamda.append(costFunc(theta_lamda_i, X_normalize, y, 0))
        cost_val_lamda.append(costFunc(theta_lamda_i, X_val_normalize, yval, 0))
        print(f"{i},", end="")
    plt.plot(lamda_list, cost_train_lamda, c='r', label="cost_train")
    plt.plot(lamda_list, cost_val_lamda, c='b', label="cost_val")
    plt.xlabel('lamda')
    plt.ylabel('cost_value')
    plt.legend()
    plt.show()
    print()
    print(cost_val_lamda)


# diffLamda(theta, X_normalize, y, X_val_normalize, yval)

theta1 = trainFindMin(theta,X_normalize,y,0)  # 在这里可以调节lamda的值来看拟合图像的状态
def plot_fit_curve():
    x = np.linspace(-80, 60, 100)
    print("x:{}".format(x.shape))
    x1 = x.reshape(100, 1)
    x1 = np.insert(x1, 0, values=1, axis=1)
    x1 = upDegree(x1, 6)
    x1 = normalization(x1, X_mean, X_std)
    y1 = x1 @ theta1
    plt.figure(figsize=(13, 8), dpi=50)
    plt.scatter(X[:, 1], y, marker='x', color='red')
    # 坐标轴范围
    plt.xlim(-100, 80)
    plt.ylim(-80, 60)
    # 坐标轴刻度
    xtick = np.arange(-100, 80, 20)
    ytick = np.arange(-80, 60, 20)
    plt.xticks(xtick)
    plt.yticks(ytick)
    plt.xlabel("water height")
    plt.ylabel("Water overflow")
    plt.plot(x, y1, 'b')
    plt.show()


# plot_fit_curve()

# 求测试集的代价函数
theta2 = trainFindMin(theta, X_normalize, y, 2.56)
cost_test = costFunc(theta2, X_test_normalize, ytest, 0)
print(f"测试集的代价函数为：{cost_test}")