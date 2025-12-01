import numpy as np
import pandas as pd
import sklearn.svm
import matplotlib.pyplot as plt
from scipy.io import loadmat


mat = loadmat(r'F:\AI\机器学习算法\model\data_sets\ex6data1.mat')
print(mat.keys(),'\n')
X = mat['X']
y = mat['y']

data = pd.DataFrame(np.hstack((X,y)), columns=['X1', 'X2','y'])
print(data,'\n')
print(min(data['X1']), max(data['X1']), min(data['X2']), max(data['X2']))

positive=data[data.y==1]
negative=data[data.y==0]
fig,ax=plt.subplots(figsize=(8,6))
ax.scatter(positive['X1'],positive['X2'],s=50,c='b',marker='o',label='positive')
ax.scatter(negative['X1'],negative['X2'],s=50,c='r',marker='x',label='negative')
ax.legend()
plt.show()

#当C =1 的时候
svc1=sklearn.svm.LinearSVC(C=1,loss='hinge',max_iter=20000) #正则化参数 C，控制过拟合和欠拟合的平衡。较小的 C 值会导致更强的正则化，较大的 C 值会导致更弱的正则化,loss为损失函数类型，max为最大迭代次数
svc1.fit(data[['X1','X2']],data['y'])# 训练模型
print(svc1.score(data[['X1','X2']],data['y']))#评估模型，计算模型的准确率


fig, ax = plt.subplots(figsize=(8, 6))
positive = data[data.y == 1]
negative = data[data.y == 0]

ax.scatter(positive['X1'], positive['X2'], label='positive', s=50, marker='+', c='r')
ax.scatter(negative['X1'], negative['X2'], label='negative', s=50, marker='o', c='b')
ax.legend(loc='best')
ax.set_xlabel('X1')
ax.set_ylabel('X2')

# 决策边界, 使用等高线表示
x1 = np.arange(0, 4.5, 0.01)
x2 = np.arange(0, 5, 0.01)
x1, x2 = np.meshgrid(x1, x2)# 生成网格点
y_pred = np.array([svc1.predict(np.vstack((a, b)).T) for (a, b) in zip(x1, x2)])# 预测
plt.contour(x1, x2, y_pred, colors='g', linewidths=.5)# 绘制等高线
plt.show()

# The confidence score for a sample is the signed distance of that sample to the hyperplane.
data['SVM1 Confidence'] = svc1.decision_function(data[['X1', 'X2']])  # 计算置信度，计算每个样本到超平面的有符号距离，即置信度分数。这个值越大，表示样本离超平面越远，模型对该样本的分类越有信心。
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(data['X1'], data['X2'], s=50, c=data['SVM1 Confidence'], cmap='seismic')  #点的颜色根据置信度分数变化

ax.set_title('SVM(C=1) Decision Confidence')#设置图形的标题。
ax.set_xlabel('X1')
ax.set_ylabel('X2')

# 决策边界, 使用等高线表示
x1 = np.arange(0, 4.5, 0.01)
x2 = np.arange(0, 5, 0.01)
x1, x2 = np.meshgrid(x1, x2)
y_pred = np.array([svc1.predict(np.vstack((a, b)).T) for (a, b) in zip(x1, x2)])
plt.contour(x1, x2, y_pred, colors='g', linewidths=.5)

plt.show()

#当C=400的时候
svc400 = sklearn.svm.LinearSVC(C=400, loss='hinge', max_iter=80000)
svc400.fit(data[['X1', 'X2']], data['y'])
svc400.score(data[['X1', 'X2']], data['y'])

fig, ax = plt.subplots(figsize=(8, 6))
positive = data[data.y == 1]
negative = data[data.y == 0]

ax.scatter(positive['X1'], positive['X2'], label='positive', s=50, marker='+', c='r')
ax.scatter(negative['X1'], negative['X2'], label='negative', s=50, marker='o', c='b')
ax.legend(loc='best')
ax.set_xlabel('X1')
ax.set_ylabel('X2')

# 决策边界, 使用等高线表示
x1 = np.arange(0, 4.5, 0.01)
x2 = np.arange(0, 5, 0.01)
x1, x2 = np.meshgrid(x1, x2)
y_pred = np.array([svc400.predict(np.vstack((a, b)).T) for (a, b) in zip(x1, x2)])
plt.contour(x1, x2, y_pred, colors='g', linewidths=.5)

plt.show()

# # The confidence score for a sample is the signed distance of that sample to the hyperplane.
data['SVM400 Confidence'] = svc400.decision_function(data[['X1', 'X2']])
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(data['X1'], data['X2'], s=50, c=data['SVM400 Confidence'], cmap='seismic')
ax.set_title('SVM(C=400) Decision Confidence')
ax.set_xlabel('X1')
ax.set_ylabel('X2')

# 决策边界, 使用等高线表示
x1 = np.arange(0, 4.5, 0.01)
x2 = np.arange(0, 5, 0.01)
x1, x2 = np.meshgrid(x1, x2)
y_pred = np.array([svc400.predict(np.vstack((a, b)).T) for (a, b) in zip(x1, x2)])
plt.contour(x1, x2, y_pred, colors='g', linewidths=.5)

plt.show()

print(data.head())