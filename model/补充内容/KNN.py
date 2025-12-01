import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

path=r'E:\AI\机器学习\model\第九节：KNN\data.txt'

data= pd.read_csv(path,header=None,names=['high','weight','label'])
#print(data.head(),'\n')

male=data[data['label'].isin(['male'])]
female=data[data['label'].isin(['female'])]

fig,ax=plt.subplots(figsize=(8,6))
ax.scatter(male['high'],male['weight'],s=50,c='b',marker='o',label='male')
ax.scatter(female['high'],female['weight'],s=50,c='r',marker='o',label='female')
ax.legend()
ax.set_xlabel('high')
ax.set_ylabel('weight')
#plt.show()
X_high=data.iloc[:,0:1]
X_weight=data.iloc[:,1:2]
data['label'] = data['label'].map({'male': 1, 'female': 0})
Y=data.iloc[:,-1].values

#均值归一化
#print(data.describe())
X_high=(X_high.values-min(X_high.values))/(max(X_high.values)-min(X_high.values))
X_weight=(X_weight.values-min(X_weight.values))/(max(X_weight.values)-min(X_weight.values))
X=np.hstack((X_high,X_weight))
#print(X,Y)

# 分割数据集为训练集和测试集
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
#定义KNN分类器
knn=KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train,Y_train)
Y_pred=knn.predict(X_test)

print("Accuracy:{:.2f}%".format(accuracy_score(Y_test, Y_pred)*100))

def predict(height,weight):
    height_normalized = (height - data['high'].min()) / (data['high'].max() - data['high'].min())
    weight_normalized = (weight - data['weight'].min()) / (data['weight'].max() - data['weight'].min())

    input_data=np.array([height_normalized,weight_normalized])
    prediction=knn.predict([input_data])
    return 'male' if prediction==1 else 'female'

user_input=input('请输入身高和体重，用空格隔开：')
try:
    height,weight=map(float,user_input.split())
except ValueError:
    print('输入无效，请输入两个数字')
else:
    prediction=predict(height,weight)
    print('预测结果：',prediction)

