import os
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch



data_path = '/home/hzy/projects/MICCAI-24/Results_LPBA40_Test/ProExtension1/save_image/S03/flow.nii.gz'

data = sitk.GetArrayFromImage(sitk.ReadImage(data_path))
print(data.shape)

num=70

# 假设deformation_field是一个二维数组，包含了x和y方向的形变
deformation_field = np.random.rand(10, 10, 2)  # 示例数据

# 创建参考网格
x = np.linspace(-0.5, 0.5, deformation_field.shape[1])
y = np.linspace(-0.5, 0.5, deformation_field.shape[0])
x, y = np.meshgrid(x, y)
points = np.column_stack([x.ravel(), y.ravel()])

# 应用形变场
deformed_points = points + deformation_field.reshape(-1, 2)

# 绘制原始网格
plt.figure(figsize=(8, 8))
plt.quiver(*points[:, :2].T, color='blue', scale=10, headwidth=3)
plt.plot(points[:, 0], points[:, 1], 'bo')

# 绘制变形后的网格
deformed_points = deformed_points.reshape(x.shape)
plt.quiver(*deformed_points[:, :2].T, color='red', scale=10, headwidth=3)
plt.plot(deformed_points[:, 0], deformed_points[:, 1], 'ro')

# 添加标题和标签
plt.title('Deformation Field Visualization')
plt.xlabel('X coordinate')
plt.ylabel('Y coordinate')

# 显示图形
plt.show()
plt.savefig('imgs/flow.png', dpi=300, bbox_inches='tight')