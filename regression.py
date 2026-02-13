# -*- coding: utf-8 -*-
"""
Created on Thu Mar 20 09:46:34 2025

@author: 26794
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error as MSE
import statsmodels.api as sm


# 读取数据
data = pd.read_excel('EXP2.xlsx', sheet_name=4)  # sheet_name=1 读取第二个 sheet


# 划分特征和目标变量
X = data.iloc[:, 8].values.reshape(-1, 1)  # 选择第一列（pre-NAB）作为特征，并进行reshape以适应线性回归
y = data.iloc[:, 11].values  # 选择第四列（d-NAB）作为目标变量

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# 标准化数据（可选）
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)  # 不能用 fit_transform，否则会泄露测试集信息

# 训练线性回归模型
lr = LinearRegression()
lr.fit(X_train, y_train)

# 预测
y_pred = lr.predict(X_test)

# 交叉验证
lr_scores = cross_val_score(lr, X_train, y_train, cv=10)

# 计算 RMSE
rmse = np.sqrt(MSE(y_test, y_pred))

# 计算 p 值（使用 statsmodels 进行 OLS 回归）
X_train_with_const = sm.add_constant(X_train)  # 添加截距项
ols_model = sm.OLS(y_train, X_train_with_const).fit()  # 训练 OLS 回归模型
p_values = ols_model.pvalues  # 获取 p 值

# 评估模型
print('R²:', lr.score(X_test, y_test))
print('MSE =', MSE(y_test, y_pred))
print('RMSE =', rmse)
print('回归系数:', lr.coef_)
print('回归系数的 p 值:', p_values[1])  # 取 p 值（第二个元素，忽略截距的 p 值）
print('截距:', lr.intercept_)
print('交叉验证均值:', lr_scores.mean())
# print('交叉验证得分:', lr_scores)
print(ols_model.summary())  # 输出完整回归结果

# 可视化结果
NAB = pd.DataFrame({'x_test': X_test.flatten(), 'y_test': y_test})  # 确保 X_test 是一维
sns.lmplot(x='x_test', y='y_test', data=NAB)

plt.show()