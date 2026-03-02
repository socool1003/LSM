import numpy as np
import matplotlib.pyplot as plt

# 学号：20253171032
x = [1, 1, 3]
y = [7, 0, 2]

# 构建矩阵A
X = np.array(x)
A = np.column_stack((x, [1, 1, 1]))

# 列向量Y
Y = np.array(y)

# 计算lstsq
r = np.linalg.lstsq(A, Y, rcond=None)

a = r[0][0] # 斜率
b = r[0][1] # 截距

print(f"斜率 a = {a: .3f}  截距 b = {b: .3f}")
print(f"最小二乘拟合： y = {a: .3f}x + {b: .3f}")

# 作图
plt.figure(figsize=(8, 6))

plt.scatter(x, y, color='red', s=75, label='original points', zorder=5)

plt.axline((0, float(b)), slope=float(a), color='blue', linewidth=2, label=f'y = {a: .3f}x + {b: .3f}')
plt.xlim(0, 4)
plt.ylim(-2, 8)

plt.title('Least Squares Regression')
plt.xlabel('X Axis')
plt.ylabel('Y Axis')
plt.legend()

plt.show()
