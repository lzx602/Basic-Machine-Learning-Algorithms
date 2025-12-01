import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy.optimize as opt
from sklearn.metrics import classification_report

#构建模型预测某个学生是否能被大学录取，你有之前申请学生的两次考试成绩和最终录取的结果，需要你构建一个评估录取的分类模型。
#学习率，控制梯度下降的速度
path='E:\AI\机器学习\model\data_sets\ex2data1.txt'
data=pd.read_csv(path,names=['Exam 1','Exam 2','Admitted']) #读取数据集，并给列命名
print(data.head())
print(data.describe()) #查看数据集的统计信息,count是行数，mean是平均值，std是标准差，min是最小值，max是最大值

positive= data[data['Admitted'].isin([1])]#筛选出Admitted列中值为1的数据
negative= data[data['Admitted'].isin([0])]
fix,ax= plt.subplots(figsize=(12,8))#设置画布大小
ax.scatter(positive['Exam 1'],positive['Exam 2'],s=50,c='b',marker='o',label='Admitted')#绘制散点图
ax.scatter(negative['Exam 1'],negative['Exam 2'],s=50,c='r',marker='x',label='Not Admitted')
ax.legend() #显示图例
ax.set_xlabel('Exam 1 Score')#设置x轴标签
ax.set_ylabel('Exam 2 Score')
plt.show()

#激活函数
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def cost(theta, X, Y):
    first = Y * np.log(sigmoid(X@theta.T))
    second = (1 - Y) * np.log(1 - sigmoid(X@theta.T))
    return -1 * np.mean(first + second)

#预处理数据
data.insert(0,'Ones',1) #在第一列插入一列全为1的列，即引入偏置项
# set X(training data) and Y(target variable)
X = data.iloc[:, 0: -1].values#取除最后一列的所有列,values用于转换为numpy数组
Y = data.iloc[:, -1].values#取最后一列
theta = np.zeros(3)
print(cost(theta, X, Y))

# 梯度下降
def gradient(theta, X, Y):
    return (1 / len(X) * X.T @ (sigmoid(X @ theta.T) - Y))

#拟合参数（优化）（优化是为了找到cost函数的最小值）
result=opt.fmin_tnc(func=cost,x0=theta,fprime=gradient,args=(X,Y))#fmin_tnc是优化函数，func是目标函数，x0是初始参数，fprime是梯度函数，args是目标函数的参数
print(cost(result[0], X, Y))

#使用Scipy.optimize.minimize拟合最优的
res = opt.minimize(fun=cost, x0=np.array(theta), args=(X, np.array(Y)), method='Newton-CG', jac=gradient)#fun是目标函数，x0是初始参数，args是目标函数的参数，method是优化方法，jac是梯度函数
print(res)
#预测函数
def predict(theta, X):#假设函数
    probability = sigmoid(X @ theta.T)
    return [1 if x >= 0.5 else 0 for x in probability]

#模型准确率
theta_min = np.matrix(result[0])
predictions = predict(theta_min, X)
correct = [1 if a^b == 0 else 0 for (a,b) in zip(predictions, Y)]
accuracy = (sum(correct) / len(correct))
print('accuracy = {0:.0f}%'.format(accuracy*100))

# support标签中出现的次数
# precision查准率，recall召回率，f1-score调和平均数
print(classification_report(Y, predictions))

#决策边界，就是定义x,y的取值范围
coef = -res.x / res.x[2] # 获取系数，res.x是优化后的参数向量，形如theta[0],theta[1],theta[2]
x = np.arange(30, 100, 0.5) #x轴取值范围
y = coef[0] + coef[1] * x #y轴取值范围,自己推导一下公式，theta0+theta1*x1+theta2*x2=0

fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(positive['Exam 1'], positive['Exam 2'], s=50, c='b', marker='o', label='Admitted')
ax.scatter(negative['Exam 1'], negative['Exam 2'], s=50, c='r', marker='x', label='Not Admitted')
ax.plot(x, y, label='Decision Boundary', c='grey')
ax.legend()
ax.set_xlabel('Exam 1 Score')
ax.set_ylabel('Exam 2 Score')
plt.show()