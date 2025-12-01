import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

##同样用的是ex1data1.txt，是有关人口跟收益的数据集，请根据人口这一特征构建一元线性回归拟合直线来预测收益。该部分代码跟题目1的基本类似，只有求cost的算法不一样，注意辨别。

##首先把数据读取进来,data是一个dataframe
path = 'E:\AI\机器学习\model\data_sets\ex1data1.txt'
data = pd.read_csv(path, header=None, names=['Population', 'Profit'])
print(data.head())

##画个散点图看看是数据怎么样分布的
data.plot(kind='scatter', x='Population', y='Profit', figsize=(12, 8))
plt.show()

##由散点图可以看出，接近直线分布，因此属于一元线性回归问题
##为方便表达假设函数，我们先给数据增加一列，全设置为1
data.insert(0, 'Ones', 1)
print(data.head())

##开始切片，将前两列赋值为X，后一列赋值为Y，此时X,Y都是dataframe
X = data.iloc[:, 0:2]
Y = data.iloc[:, 2:3]
print(X.head())
print(Y.head())

##将X,Y变成矩阵形式，X指的是“特征矩阵”，Y指的是“利润向量”
X = np.matrix(X.values)  # X大小97×2
Y = np.matrix(Y.values)  # Y大小97×1

##初始化参数向量,大小为1×2
theta = np.matrix(np.array([0, 0]))


##搭建cost函数的计算函数computeCost()
def computeCost(X, Y, theta):
    hypothesis = X * theta.T  # 假设函数h(x)
    inner = np.power(hypothesis - Y, 2)
    cost = np.sum(inner) / (2 * len(X))  # cost函数的值
    return cost


##搭建正则方程算法的应用函数normalEqn()
def normalEqn(X, Y):
    theta = np.linalg.inv(X.T @ X) @ X.T @ Y
    return theta


# 画出经过多次迭代后的拟合直线，先训练模型
theta = normalEqn(X, Y)

# 开始画图
x = np.linspace(data.Population.min(), data.Population.max(), 100)
f = theta[0, 0] + theta[0, 1] * x

plt.figure(figsize=(12, 8))
plt.xlabel('Population')
plt.ylabel('Profit')
l1 = plt.plot(x, f, label='Prediction', color="red")
l2 = plt.scatter(data.Population, data.Profit, label='Training Data', )
plt.legend(loc='best')
plt.title('Predicted Profit vs Population Size')
plt.show()