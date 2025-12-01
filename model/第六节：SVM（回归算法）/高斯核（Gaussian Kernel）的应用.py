import numpy as np
import pandas as pd
import sklearn.svm
from scipy.io import loadmat
import matplotlib.pyplot as plt

#定义高斯核函数
def gaussian_kernel(x1, x2, sigma):
    return np.exp(- np.power(x1-x2, 2).sum() / (2*sigma**2))

mat = loadmat(r'F:\AI\机器学习算法\model\data_sets\ex6data2.mat') #r+\ ,\\, /
X = mat['X']
y = mat['y']

data = pd.DataFrame(np.hstack((X,y)), columns=['X1', 'X2','y'])
print(data.head(),'\n')
print(data.shape,'\n')

positive=data[data.y==1]
negative=data[data.y==0]
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(positive['X1'], positive['X2'], label='positive', s=50, marker='o', c='r')
ax.scatter(negative['X1'], negative['X2'], label='negative', s=50, marker='o', c='b')
ax.legend(loc='best')
ax.set_xlabel('X1')
ax.set_ylabel('X2')
plt.show()


#设置C=100，gamma=1
#gamma和sigma成反比，gamma越小即sigma越大，gaussian kernek越"胖"，模型越容易under fitting
svc1 = sklearn.svm.SVC(C=100, kernel='rbf', gamma=1, probability=True)
svc1.fit(data[['X1', 'X2']], data['y'])
print(svc1.score(data[['X1', 'X2']], data['y']),'\n')

positive = data[data.y == 1]
negative = data[data['y'] == 0]

fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(positive['X1'], positive['X2'], label='positive', s=50, marker='o', c='r')
ax.scatter(negative['X1'], negative['X2'], label='negative', s=50, marker='o', c='b')
ax.legend(loc='best')
ax.set_xlabel('X1')
ax.set_ylabel('X2')

# 决策边界, 使用等高线表
x1 = np.arange(0.04, 1, 0.01)
x2 = np.arange(0.4, 1, 0.01)
x1, x2 = np.meshgrid(x1, x2)
y_pred = np.array([svc1.predict(np.vstack((a, b)).T) for (a, b) in zip(x1, x2)])
plt.contour(x1, x2, y_pred, colors='g', linewidths=.5)

plt.show()




#设置C=100，gamma=10
svc10 = sklearn.svm.SVC(C=100, kernel='rbf', gamma=10, probability=True)
svc10.fit(data[['X1', 'X2']], data['y'])
print(svc10.score(data[['X1', 'X2']], data['y']))

positive = data[data.y == 1]
negative = data[data['y'] == 0]

fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(positive['X1'], positive['X2'], label='positive', s=50, marker='o', c='r')
ax.scatter(negative['X1'], negative['X2'], label='negative', s=50, marker='o', c='b')
ax.legend(loc='best')
ax.set_xlabel('X1')
ax.set_ylabel('X2')

# 决策边界, 使用等高线表示
x1 = np.arange(0.04, 1, 0.01)
x2 = np.arange(0.4, 1, 0.01)
x1, x2 = np.meshgrid(x1, x2)
y_pred = np.array([svc10.predict(np.vstack((a, b)).T) for (a, b) in zip(x1, x2)])
plt.contour(x1, x2, y_pred, colors='g', linewidths=.5)

plt.show()