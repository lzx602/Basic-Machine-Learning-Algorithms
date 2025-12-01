import numpy as np
import pandas as pd
from scipy.io import loadmat
import matplotlib.pyplot as plt

data=loadmat(r'F:\AI\机器学习算法\model\data_sets\ex7data2.mat')

X = data['X']  # X的维度为：（300*2）

# 看一下数据集的散点图
def plot_pic(X):
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c='purple', s=150)
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.legend()
    plt.show()
plot_pic(X)

# 找离聚类中心最近的值
def find_closest(X, initial_centroids):
    count_data = X.shape[0] # 数据的数量
    count_centroids = initial_centroids.shape[0] # 聚类中心的数量
    title_list = []
    # 下面将数据集放到dataframe框架中，并赋上每一列的名称（X0,X1,X2..）
    for j in range(X.shape[1]):
        str1 = 'X' + str(j)
        title_list.append(str1)
    classify = pd.DataFrame(X, columns=title_list)
    color = []  # 用于存放每一组数据距离某一个最近的聚类下标
    # 下面双层循环，目的是记录每一组数据其最近的聚类下标
    for i in np.arange(count_data):  # 外层循环用来便利所有数据，按行数来定
        closest_distance = 1000000;  # 设置一个大距离，便于在比较距离时能更好的选择
        closest_distance_index = 0;  # 暂时记录每组数据最近的聚类下标，每次都会加到color列表中
        for j in np.arange(count_centroids):  # 内层循环用来遍历所有聚类中心，找出本组数据距离最短的聚类
            cruent_distance = np.power((X[i, :] - initial_centroids[j, :]), 2).sum()  # 勾股定理来求俩点之间的距离
            if (cruent_distance < closest_distance):  # 如果此聚类离本组数据距离更短，那么更新下标与距离
                closest_distance = cruent_distance
                closest_distance_index = j

        color.append(closest_distance_index)
    classify['color'] = color  # 将分配好的数据聚类下标，加到框架的最后一列，一一对应
    return classify

#随机初始化聚类中心，如果数据集较小，或者聚类中心很明显的话，可以手动初始化聚类中心
k = 3  # 聚类中心的数量，这里与原代码保持一致为3个聚类中心
m, n = X.shape
initial_centroids = X[np.random.choice(m, k, replace=False)]#np.random.choice从m个元素中随机选择k个元素，replace=False表示不重复选择
print(find_closest(X,initial_centroids),'\n')

# 移动聚类中心的位置
def move_centroids(initial_centroids, classify):
    count_centroids_row, count_centroids_column = initial_centroids.shape  # 获取聚类中心的行和列
    for i in range(count_centroids_row): # 遍历所有的聚类中心
        color0 = classify['color'].isin([i]) # 找出以当前聚类中心为下标的所有数据，isin()表示是否为i
        for k in range(count_centroids_column):
            str1 = 'X' + str(k)
            initial_centroids[i][k] = (classify[color0][str1].sum()) * (1 / len(classify[color0][str1]))
    return initial_centroids

classify = find_closest(X,initial_centroids)
centriods = move_centroids(initial_centroids,classify)
print(centriods)

# 下面执行kmeans算法
def run_kmeans(X, initial_centroids, update_times):
    centroids = initial_centroids
    for i in range(update_times):
        classify = find_closest(X, centroids) # 簇分配
        centroids = move_centroids(centroids, classify) # 更新聚类中心
    return classify, centroids

# 画出分类之后的图片
def plot_devided(classify):
    plt.figure(figsize=(13, 8))
    color0 = classify['color'].isin([0])
    color1 = classify['color'].isin([1])
    color2 = classify['color'].isin([2])
    plt.scatter(classify[color0]['X0'], classify[color0]['X1'], s=100, c='r')
    plt.scatter(classify[color1]['X0'], classify[color1]['X1'], s=100, c='purple')
    plt.scatter(classify[color2]['X0'], classify[color2]['X1'], s=100, c='y')
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.legend()
    plt.show()

classify1,centroids1 = run_kmeans(X,initial_centroids,20)
plot_devided(classify1)

