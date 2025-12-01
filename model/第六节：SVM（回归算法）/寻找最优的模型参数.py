import numpy as np
import pandas as pd
import sklearn.svm
from scipy.io import loadmat
import matplotlib.pyplot as plt

#定义高斯核函数
def gaussian_kernel(x1, x2, sigma):
    return np.exp(- np.power(x1-x2, 2).sum() / (2*sigma**2))

mat = loadmat(r'F:\AI\机器学习算法\model\data_sets\ex6data3.mat')
X = mat['X']
y = mat['y']

data = pd.DataFrame(np.hstack((X,y)), columns=['X1', 'X2','y'])
print(data.head(),'\n')
print(data.shape,'\n')

positive=data[data.y==1]
negative=data[data.y==0]
fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(positive['X1'], positive['X2'], label='positive', s=50, marker='o', c='r')
ax.scatter(negative['X1'], negative['X2'], label='negative', s=50, marker='o', c='b')
ax.legend(loc='best')
ax.set_xlabel('X1')
ax.set_ylabel('X2')
plt.show()

Cvalues = (0.01, 0.03, 0.1, 0.3, 1., 3., 10., 30.)
sigmavalues = Cvalues
best_pair, best_score = (0, 0), 0

# 遍历所有可能的 C 和 sigma 值组合,得到最优的C和sigma
for C in Cvalues:
    for sigma in sigmavalues:
        gamma = np.power(sigma,-2.)/2  # 根据 sigma 计算 gamma 参数
        svc = sklearn.svm.SVC(C=C, kernel='rbf', gamma=gamma, probability=True)
        svc.fit(data[['X1', 'X2']], data['y'])
        score=svc.score(data[['X1', 'X2']], data['y'])
        if score > best_score:  # 如果当前组合的评分更高，则更新最佳参数对
            best_score = score
            best_pair = (C, sigma)
print('best_pair={}, best_score={}'.format(best_pair, best_score))


#设置C和gamma
sigma = 0.1
gamma = np.power(sigma, -2.0) / 2  # 计算 gamma 参数，公式为 gamma = 1 / (2 * sigma^2)
svc = sklearn.svm.SVC(C=1, kernel='rbf', gamma=gamma, probability=True)
svc.fit(data[['X1', 'X2']], data['y'])
print(svc.score(data[['X1', 'X2']], data['y']))

positive = data[data.y == 1]
negative = data[data['y'] == 0]

fig, ax = plt.subplots(figsize=(12, 8))
ax.scatter(positive['X1'], positive['X2'], label='positive', s=50, marker='o', c='r')
ax.scatter(negative['X1'], negative['X2'], label='negative', s=50, marker='o', c='b')
ax.legend(loc='best')
ax.set_xlabel('X1')
ax.set_ylabel('X2')

# 决策边界, 使用等高线表示
x1 = np.arange(-1, 1, 0.01)
x2 = np.arange(-1, 1, 0.01)
x1, x2 = np.meshgrid(x1, x2)
y_pred = np.array([svc.predict(np.vstack((a, b)).T) for (a, b) in zip(x1, x2)])
plt.contour(x1, x2, y_pred, colors='g', linewidths=.5)

plt.show()