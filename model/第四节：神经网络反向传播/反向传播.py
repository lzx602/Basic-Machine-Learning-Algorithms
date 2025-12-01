#coding=utf-8
import numpy as np
import pandas as pd
from scipy.io import loadmat
import scipy.optimize as opt
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report  # 这个包是评价报告

def load_data(path):
    data = loadmat(path)
    x = data['X']
    y = data['y']
    return x,y

path_data = 'E:\AI\机器学习\model\data_sets\ex4data1.mat'

x1,y1= load_data(path_data)
print(x1.shape,y1.shape)
print(y1)

# 加入偏置项
x1_new = np.insert(x1,0,values=1,axis=1)
print(x1_new.shape)

# 将输入变量 y1 转换为 one-hot 编码形式，在分类问题中，用于将类别标签转换为向量形式，便于机器学习模型处理。
y1_new = []
for i in y1:
    y_array = np.zeros(10)
    y_array[i-1] = 1
    y1_new.append(y_array)
y1_new = np.array(y1_new)
print(y1_new.shape)

# 获取权重
path_theta = 'E:\AI\机器学习\model\data_sets\ex4weights.mat'
theta = loadmat(path_theta)
theta1 = theta['Theta1']  # (25, 401)
theta2 = theta['Theta2']  # (10, 26)
print(theta1.shape)
print(theta2.shape)

# 序列化权重参数：将θ1和θ2合并转化为一维数组，目的是为了后续的优化过程
def serialize(a,b):
    return np.append(a.flatten(),b.flatten())
theta_serialize = serialize(theta1,theta2)
print(theta_serialize.size)

# 解序列化权重参数
def deserialize(theta_serialize):
    theta1 = theta_serialize[:25*401].reshape(25,401)
    theta2 = theta_serialize[25*401:].reshape(10,26)
    return theta1,theta2

# 前向传播，激活函数
def sigmoid(z):
    return 1/(1+np.exp(-z))

#向前传播函数
def feedforword(theta,x):
    t1,t2 = deserialize(theta)
    # 前面已经插入过偏置单元，这里就不用插入了
    a1 = x
    z2 = a1 @ t1.T
    a2 = np.insert(sigmoid(z2),0,values=1,axis=1)
    z3 = a2 @ t2.T
    a3 = sigmoid(z3)
    return a1,z2,a2,z3,a3

a1,z2,a2,z3,h = feedforword(theta_serialize,x1_new,)
print(a1,z2,a2,z3,h)


# 无正则化代价函数
def costfunction(theta,x,y):
    a1, z2, a2, z3, h = feedforword( theta,x)
    J = - np.sum(y * np.log(h) + (1-y) * np.log(1-h))/len(x)
    return J
print(costfunction(theta_serialize,x1_new,y1_new))


# 有正则化代价函数
def regular_costf(theta,x,y,lam):
    t1,t2 = deserialize(theta)
    # 注意这里是从1 开始
    part1 = np.sum(np.power(t1[:,1:],2))
    part2 = np.sum(np.power(t2[:,1:],2))
    reg = lam * (part1+part2) / (2*len(x))
    return costfunction(theta,x,y) + reg
print(regular_costf(theta_serialize,x1_new,y1_new,1))

# 反向传播
# sigmoid gradient  对z求偏导
def sigmoid_gradient(z):
    return sigmoid(z) * (1-sigmoid(z))


# 随机初始化权重参数，注意这里初始化的权重参数不同于开头导入的权重参数
def random_init(size):
    # 服从均匀分布的范围中随机返回size大小的值
    return np.random.uniform(-0.12,0.12,size)


# 检查一下各参数的维度
t1,t2 = deserialize(theta_serialize)
print('a1', a1.shape,'t1', t1.shape)
print('z2', z2.shape)
print('a2', a2.shape, 't2', t2.shape)
print('z3', z3.shape)
print('a3', h.shape)


# 反向传播梯度下降
def gradient(theta,x,y):
    t1,t2 = deserialize(theta)
    a1, z2, a2, z3, h = feedforword(theta, x)
    d3 = h - y #(5000,10)
    d2 = d3 @ t2[:,1:] * sigmoid_gradient(z2) #(5000,25)
    D2 = d3.T @ a2  # (10,26)
    D1 = d2.T @ a1 # (25,401)
    D = (1 / len(x)) * serialize(D1,D2)  # (1025,)
    return D


# 梯度检测
def gradient_cheecking(theta,x,y,e):
    #定义数值梯度计算函数
    def a_numeric_grad(plus,minus):     #plus 和 minus 分别是权重参数加上和减去一个小扰动 e 后的新权重向量。
        # 对每个参数theta计算数值梯度，即理论梯度
        return (costfunction(plus,x,y) - costfunction(minus,x,y)) / (e * 2)
    numeric_grad = [] #初始化数值梯度列表
    for i in range(len(theta)):  #计算每个权重参数的数值梯度
        plus = theta.copy()
        minus = theta.copy()
        plus[i] = plus[i] + e
        minus[i] = minus[i] - e
        grad_i = a_numeric_grad(plus,minus)
        numeric_grad.append(grad_i)
    #将数值梯度列表转换为 NumPy 数组
    numeric_grad = np.array(numeric_grad)
    #计算解析梯度
    analytic_grad = regularized_gradient(theta,x,y)
    #计算相对误差
    diff = np.linalg.norm(numeric_grad - analytic_grad) / np.linalg.norm(numeric_grad + analytic_grad)
    print(
        'If your backpropagation implementation is correct,\nthe relative difference will be smaller than 10e-9 (assume epsilon=0.0001).\nRelative Difference: {}\n'.format(
            diff))


# 有正则化的梯度下降
def regularized_gradient(theta,x,y,lam):
    # 不惩罚偏执单元的参数
    D1,D2 = deserialize(gradient(theta,x,y))
    t1[:,0] = 0
    t2[:,0] = 0
    reg_D1 = D1 + (lam / len(x)) * t1
    reg_D2 = D2 + (lam / len(x)) * t2
    return serialize(reg_D1,reg_D2)

# 最优化函数
def nn_training(x,y):
    init_theta = random_init(10285) # 25*401+10*26
    result = opt.minimize(fun=regular_costf,x0 = init_theta,args=(x,y,1),method='TNC',jac = regularized_gradient,options={'maxiter':400})
    return result
result = nn_training(x1_new,y1_new)
print(result)


# 计算精度
_, _, _, _, h = feedforword(result.x, x1_new)
y_pred = np.argmax(h, axis=1) + 1
print(classification_report(y1,y_pred))

# 可视化隐藏层
def plot_hidden(theta):
    t1, _ = deserialize(theta)
    t1 = t1[:, 1:]  # （25，400）
    fig,ax_array = plt.subplots(5, 5, sharex=True, sharey=True, figsize=(6,6))
    for row in range(5):
        for column in range(5):
            ax_array[row, column].matshow(t1[row * 5 + column].reshape(20, 20), cmap='gray_r')
            plt.xticks([])
            plt.yticks([])
    plt.show()

plot_hidden(result.x)

