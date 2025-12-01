import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.io import loadmat

data =loadmat('E:\AI\机器学习\model\data_sets\ex8data1.mat')
print(data.keys())
xtest=data['X']
xval=data['Xval']
yval=data['yval']
print(xtest.shape,xval.shape,yval.shape,'\n')

def plot_pic(xtest):
    plt.figure(figsize=(8,6))
    plt.scatter(xtest[:,0],xtest[:,1],c='b',s=150)
plot_pic(xtest)
#plt.show()

#从图像上来看，部分点的分布明显有异常

# 获取获取平均值和方差
def get_gaussian_parameters(Xtest):
    x_rows, x_colums = xtest.shape
    mean_matrix = Xtest.sum(0) * (1 / x_rows)  # sum0是行求和，sum1是列求和,这里得到的是每个特征值的平均值mu
    variance_matrix = np.power(Xtest - mean_matrix, 2).sum(0) * (1 / x_rows)  # 里面存放每个特征值的方差
    return mean_matrix, variance_matrix

mean_matrix,variance_matrix = get_gaussian_parameters(xtest)
print(mean_matrix,variance_matrix,'\n')

# 高斯函数
def get_gaussian(mean_matrix, variance_matrix, xtest):
    x_rows, x_colums = xtest.shape
    front = np.power(2 * np.pi * np.power(variance_matrix, 1 / 2), 1 / 2 * (-1))  # 公式前一部分
    back = np.exp(-np.power(xtest - mean_matrix, 2) / (2 * variance_matrix))  # 公式后一部分
    p = front * back
    p_matrix = np.prod(p, axis=1)  # 得到一个1*307的矩阵，每一列都是已经算好的，根据公式累乘就行
    return p_matrix

p_matrix=get_gaussian(mean_matrix, variance_matrix, xtest)
print(p_matrix,'\n')
print(p_matrix.shape,'\n')


# 画一下高等线图
def plot_countour(mean_matrix, variance_matrix, xtest):
    plt.figure(figsize=(8, 6))
    x = np.linspace(0, 30, 100)
    y = np.linspace(0, 30, 100)
    xx, yy = np.meshgrid(x, y)  # 将xy绘制成网格，xx,yy分别是网格的所有横纵坐标
    zz = np.c_[xx.ravel(), yy.ravel()]  # 将网格中每一个小网格的坐标都放入z中，然后进行高斯函数求值（10000，2）
    p = get_gaussian(mean_matrix, variance_matrix, zz)  # 高斯函数返回的是（10000，）维度的矩阵
    p = p.reshape(xx.shape)  # 重新绘制成网格的形态（100，100）
    cont_levels = [10 ** h for h in range(-20, 0, 3)]
    plt.contour(xx, yy, p, cont_levels)  # xx,yy代表的是底部平面，平面由网格组成，每个网格的值也就是P值，就是高度，高度越高代表概率越大
    plt.scatter(xtest[:, 0], xtest[:, 1], c='purple', s=100)

plot_countour(mean_matrix,variance_matrix,xtest)
plt.show()


# 下面构造一个评分函数，判断边界函数是否够好
def predict_score(p, yval, e):
    p = p.reshape(yval.shape)
    rows, columns = yval.shape
    TP = 0
    FP = 0
    TN = 0
    FN = 0
    prec = 0
    rec = 0
    F1 = 0
    # p ( x ) < ε 被认为异常（y = 1），p ( x ) < ε(y = 0) 被认为正常
    for i in range(rows):
        if (p[i, :] > e):  # 预测为0
            if (yval[i, :] == 0):
                TN += 1  # 实际为0
            else:
                FN += 1  # 实际为1

        if (p[i, :] < e):  # 预测为1
            if (yval[i, :] == 1):
                TP += 1  # 实际为1
            else:
                FP += 1  # 实际为0

    if (TP + FP):
        prec = TP / (TP + FP)
    if (TP + FN):
        rec = TP / (TP + FN)
    if (prec + rec):
        F1 = (2 * prec * rec) / (prec + rec)

    return F1

# 下面构造select函数，用来选出最好的ε作为分解条件,这个ε值用于将数据分为正常和异常
def select_beste(p, yval):
    p_max = np.max(p)
    p_min = np.min(p)
    e_list = np.linspace(p_min, p_max, 1000)
    best_score = 0
    final_e = p_min
    for i in e_list:
        cur_score = predict_score(p, yval, i)
        if (cur_score > best_score):
            best_score = cur_score
            final_e = i
    return best_score, final_e


best_score, final_e = select_beste(p_matrix, yval)
print(f"best_score:{best_score}       final_e:{final_e}")   #这里的best_score的结果就是F1值

p_matrix1 = get_gaussian(mean_matrix,variance_matrix,xtest)  # 这个p矩阵一定要是Xtest的
weird_point = np.where(p_matrix1 < final_e)[0]
plot_countour(mean_matrix,variance_matrix,xtest)
plt.scatter(xtest[weird_point,0],xtest[weird_point,1],edgecolors='r',s=300,facecolors='none')
print(weird_point) #显示异常的点
plt.show()