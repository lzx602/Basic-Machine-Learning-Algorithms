import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.optimize as opt
from sklearn.metrics import classification_report

#你是工厂主管，你有一些芯片在两次测试的结果，你需要决定它们是否合格，你手里有之前的结果，现在需要构建一个逻辑回归模型进行预测。

# 读取数据
path = 'E:\\AI\\机器学习\\model\\data_sets\\ex2data2.txt'
data = pd.read_csv(path, header=None, names=['Test1', 'Test2', 'Accepted'])
print(data.head())
print(data.describe())

# 分离正负样本
positive = data[data.Accepted.isin([1])]
negative = data[data.Accepted.isin([0])]

# 绘制散点图
fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(positive['Test1'], positive['Test2'], s=50, c='b', marker='o', label='Accepted')
ax.scatter(negative['Test1'], negative['Test2'], s=50, c='r', marker='x', label='Rejected')
ax.legend()
ax.set_xlabel('Test1 Score')
ax.set_ylabel('Test2 Score')
plt.show()

# 特征映射函数
def feature_mapping(x, y, power, as_ndarray=False):
    data = {'f{0}{1}'.format(i-p, p): np.power(x, i-p) * np.power(y, p)
            for i in range(0, power+1)
            for p in range(0, i+1)
           }
    if as_ndarray:
        return pd.DataFrame(data).values
    else:
        return pd.DataFrame(data)

# 提取特征和标签
x1 = data['Test1'].values
x2 = data['Test2'].values
Y = data['Accepted'].values

# 特征映射，用于绘制更复杂的曲面
data_mapped = feature_mapping(x1, x2, power=6)
print(data_mapped.head())

# 添加偏置项
# 计算特征映射后的特征数
num_features = data_mapped.shape[1]
theta = np.zeros(num_features)

# 将特征映射后的数据转换为 NumPy 数组
X = feature_mapping(x1, x2, power=6, as_ndarray=True)

# 定义 Sigmoid 函数
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 定义逻辑回归的成本函数
def cost(theta, X, Y):
    m = len(Y)
    predictions = sigmoid(X @ theta)
    first = Y * np.log(predictions)
    second = (1 - Y) * np.log(1 - predictions)
    return -1 * np.sum(first + second) / m

# 定义正则化成本函数
def regularized_cost(theta, X, Y, l=1):
    m = len(Y)
    theta_1n = theta[1:]
    regularized_term = l / (2 * m) * np.sum(np.power(theta_1n, 2))
    return cost(theta, X, Y) + regularized_term

# 打印初始成本
print(cost(theta, X, Y))
print(regularized_cost(theta, X, Y, l=1))

# 定义梯度下降函数
def gradient(theta, X, Y):
    return (1 / len(X) * X.T @ (sigmoid(X @ theta.T) - Y))

# 定义正则化梯度下降函数
def regularized_gradient(theta, X, Y, l=1):
    theta_1n = theta[1:]
    regularized_theta = l / len(X) * theta_1n
    #     regularized_theta[0] = 0
    regularized_term = np.concatenate([np.array([0]), regularized_theta])

    return gradient(theta, X, Y) + regularized_term
# 打印初始梯度
print(gradient(theta, X, Y))
print(regularized_gradient(theta, X, Y, l=1))

# 定义优化器
res = opt.minimize(fun=regularized_cost, x0=theta, args=(X, Y), method='Newton-CG', jac=regularized_gradient)
print(res)

def predict(theta, X):
    probability = sigmoid(X @ theta.T)
    return probability >= 0.5

#输出模型准确率
Y_pred = predict(res.x, X)
print(classification_report(Y, Y_pred))



#找到决策边界上的点
def find_decision_boundary(density, power, theta, threshhold):
    t1 = np.linspace(-1, 1.2, density)
    t2 = np.linspace(-1, 1.2, density)
    cordinates = [(x, y) for x in t1 for y in t2]
    x_cord, y_cord = zip(*cordinates)
    mapped_cord = feature_mapping(x_cord, y_cord, power)

    pred = mapped_cord.values @ theta.T
    decision = mapped_cord[np.abs(pred) <= threshhold]

    return decision.f10, decision.f01

#绘制决策边界以及数据点
def draw_boundary(power, l):
    density = 1000
    threshhold = 2 * 10 ** -3
    theta = res.x
    x, y = find_decision_boundary(density, power, theta, threshhold)
    positive = data[data['Accepted'].isin([1])]
    negative = data[data['Accepted'].isin([0])]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(positive['Test1'], positive['Test2'], s=50, c='b', marker='o', label='Accepted')
    ax.scatter(negative['Test1'], negative['Test2'], s=50, c='g', marker='x', label='Rejected')
    ax.scatter(x, y, s=50, c='r', marker='.', label='Decision Boundary')
    ax.legend()
    ax.set_xlabel('Test1 Score')
    ax.set_ylabel('Test2 Score')
    plt.show()

#正常拟合
draw_boundary(6, l=1)
#过拟合，l=0的时候，即未使用正则化
draw_boundary(6, l=0)
#欠拟合，l过大
draw_boundary(6, l=100)