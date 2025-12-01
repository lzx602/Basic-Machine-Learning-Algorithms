import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

##用的是ex1data1.txt，是有关人口跟收益的数据集，请根据人口这一特征构建一元线性回归拟合直线来预测收益。

##首先把数据读取进来,data是一个dataframe
path = r'F:\AI\机器学习算法\model\data_sets\ex1data1.txt'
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
    hypothesis = X * theta.T  # 假设函数h(x),这里之所以要转置是因为theta是1×2的矩阵，而X是97×2的矩阵，所以要转置一下才能相乘
    inner = np.power(hypothesis - Y, 2)
    cost = np.sum(inner) / (2 * len(X))  # cost函数的值
    return cost #公式为J(θ) = 1/2m * Σ(hθ(xi) - yi)^2


##搭建梯度下降算法的应用函数gradientDescent()
def gradientDescent(X, Y, theta, alpha, iters):
    temp = np.matrix(np.zeros(theta.shape))  # 创建一个跟输入theta一样大小的0数组，并改为矩阵形式，在该例子中是1×2，用于存放临时的theta值
    num_of_parameters = int(theta.shape[1])  # 参数的个数，即theta的个数，本例是2个，分别是theta0和theta1
    cost = np.zeros(iters)  # 创建一个跟迭代次数一样大的零向量，用于存放每一次迭代后的cost，后面用于画cost关于跌迭代次数的曲线

    for i in range(iters):
        error = X * theta.T - Y  # 计算第i次迭代时所有97个预测值跟真值之间的误差，存到error矩阵中，大小97×1

        for j in range(num_of_parameters):  # 对2个参数分别计算(回顾3.1.3节中将梯度下降算法跟回归模型结合后的公式)
            term = np.sum(np.multiply(error, X[:, j]) / len(X))  # 梯度计算
            temp[0, j] = temp[0, j] - alpha  * term  # 分别更新theta0和theta1

        theta = temp  # 将每次迭代完的theta0和theta1存到theta中作为输出
        cost[i] = computeCost(X, Y, theta)  # 计算每次迭代更新后的cost

    return theta, cost

'''整个算法过程如下：首先初始化theta为0，0，然后计算误差，即当前的y=theta1*x + theta0的值减去真实的y值得到的结果
然后根据这个误差,你可以通过梯度公式计算得到每个参数的梯度,即(误差*xj)的总数除x总数(m)
最后再用这个得到的梯度去更新theta的值,即theta=theta-学习率*梯度'''


# 画出经过多次迭代后的拟合直线，先训练模型
alpha = 0.001
iters = 1000
theta, cost = gradientDescent(X, Y, theta, alpha, iters)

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

# 再画出cost关于迭代次数的曲线
plt.figure(figsize=(12, 8))
plt.xlabel('Iteration')
plt.ylabel('Cost')
plt.title('Error vs Training Epoch')
plt.plot(np.arange(iters), cost, 'r')
plt.show()