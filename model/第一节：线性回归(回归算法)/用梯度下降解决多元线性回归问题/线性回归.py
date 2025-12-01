import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

##用的是ex1data2.txt，是有关面积、卧室数和房价的数据集，请根据面积、卧室数这2个特征构建多元线性回归拟合平面来预测房价。

# 代价函数
def computeCost(X, Y, theta):
    hypothesis = X * theta.T  # 假设函数h(x)
    inner = np.power(hypothesis - Y, 2)
    cost = np.sum(inner) / (2 * len(X))  # cost函数的值
    return cost


# 梯度下降函数
def gradientDescent(X, Y, theta, alpha, iters):
    temp = np.matrix(np.zeros(theta.shape))  # 创建一个跟输入theta一样大小的0数组，并改为矩阵形式
    num_of_parameters = int(theta.shape[1])  # 参数的个数，即theta的个数
    cost = np.zeros(iters)  # 创建一个跟迭代次数一样大的零向量，用于存放每一次迭代后的cost，后面用于画cost关于跌迭代次数的曲线

    for i in range(iters):
        error = X * theta.T - Y

        for j in range(num_of_parameters):  # 对j个参数分别计算(回顾3.1.3节中将梯度下降算法跟回归模型结合后的公式)
            term = np.multiply(error, X[:, j])  # 计算公式中加和符号后面的部分
            temp[0, j] = temp[0, j] - alpha / len(X) * np.sum(term)  # 分别更新thetaj

        theta = temp  # 将每次迭代完的thetaj存到theta中作为输出
        cost[i] = computeCost(X, Y, theta)  # 计算每次迭代更新后的cost

    return theta, cost


# 导入数据
path = 'E:\AI\机器学习\model\data_sets\ex1data2.txt'
data = pd.read_csv(path, header=None, names=['Size', 'Bedrooms', 'Price'])
print(data.head())

# 保存未经任何数据预处理的mean(均值),std(方差),mins,maxs,data
means = data.mean().values
stds = data.std().values
mins = data.min().values
maxs = data.max().values
data_ = data.values
print(data.describe())

# 特征归一化
data = (data - data.mean()) / data.std()
print(data.head())

# 加一列特征，全部设为1
data.insert(0, 'Ones', 1)
print(data.head())

# 设置X (特征矩阵) and Y(房价向量，也是target variable)
cols = data.shape[1]
X = data.iloc[:, :cols - 1]
Y = data.iloc[:, cols - 1:cols]

# 将X,Y变成矩阵形式，X指的是“特征矩阵”，Y指的是“房价向量”
X = np.matrix(X.values)
Y = np.matrix(Y.values)

# 初始化参数向量，大小为3×1
theta = np.matrix(np.array([0, 0, 0]))

# 在数据集上使用多元线性回归
alpha = 0.01
iters = 1000
theta, cost = gradientDescent(X, Y, theta, alpha, iters)

# 计算一下该训练完之后该多元线性模型的cost
computeCost(X, Y, theta)

# 画出cost图像
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(np.arange(iters), cost, 'r')
ax.set_xlabel('Iterations')
ax.set_ylabel('Cost')
ax.set_title('Error vs Traing Epoch')
plt.show()


# 参数转化为特征归一化之前的原来值。为什么要做这一步呢？是我们在进行梯度下降算法的时候，
# theta值是用归一化的特征值训练出来的，因此，我们想要在原始的数据散点图中画出拟合平面，
# 就得把theta转换回缩放之前本应该的值
def theta_transform(theta, means, stds):
    temp = means[:-1] * theta[1:] / stds[:-1]
    theta[0] = (theta[0] - np.sum(temp)) * stds[-1] + means[-1]
    theta[1:] = theta[1:] * stds[-1] / stds[:-1]
    return theta.reshape(1, -1)


theta_ = np.array(theta.reshape(-1, 1))
means = means.reshape(-1, 1)
stds = stds.reshape(-1, 1)
transform_theta = theta_transform(theta_, means, stds)
print(transform_theta)


# 预测房价
def predictPrice(x1, x2, theta):
    return theta[0, 0] + theta[0, 1] * x1 + theta[0, 2] * x2


# 取面积是2104, 卧室数是3, 真实价格是399900的做一次预测，得到预测值大概是356006，比较接近
price = predictPrice(2104, 3, transform_theta)
print(price)

# 画出拟合平面
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure()
ax = Axes3D(fig)
X_ = np.arange(mins[0], maxs[0] + 1, 1)
Y_ = np.arange(mins[1], maxs[1] + 1, 1)
X_, Y_ = np.meshgrid(X_, Y_)
Z_ = transform_theta[0, 0] + transform_theta[0, 1] * X_ + transform_theta[0, 2] * Y_

# 手动设置角度
# ax.view_init(elev = 25,azim = 125)

ax.set_xlabel('Size')
ax.set_ylabel('Bedrooms')
ax.set_zlabel('Price')

ax.plot_surface(X_, Y_, Z_, rstride=1, cstride=1, color='red')

ax.scatter(data_[:, 0], data_[:, 1], data_[:, 2])
plt.show()

# 画另一个图
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure()
ax = Axes3D(fig)
X_ = np.arange(mins[0], maxs[0] + 1, 1)
Y_ = np.arange(mins[1], maxs[1] + 1, 1)
X_, Y_ = np.meshgrid(X_, Y_)
Z_ = transform_theta[0, 0] + transform_theta[0, 1] * X_ + transform_theta[0, 2] * Y_

# 手动设置角度
ax.view_init(elev=10, azim=80)

ax.set_xlabel('Size')
ax.set_ylabel('Bedrooms')
ax.set_zlabel('Price')

ax.set_xticks(())
ax.set_yticks(())
ax.set_zticks(())
ax.plot_surface(X_, Y_, Z_, rstride=1, cstride=1, color='red')

ax.scatter(data_[:, 0], data_[:, 1], data_[:, 2])
plt.show()