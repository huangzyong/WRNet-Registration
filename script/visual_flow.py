# 将形变图绘制出来，重叠在 moving image 上

import numpy as np
import matplotlib.pyplot as plt
import SimpleITK as sitk
from scipy.ndimage import map_coordinates

# 读取moving图像
data = sitk.GetArrayFromImage(sitk.ReadImage("/home/hzy/projects/MICCAI-24/Results_LPBA40_Test/ProExtension/save_image/S03/moving.nii.gz"))
print('data: ', data.shape)
image = data[60, :, :]
# 假设你有形变场 u 和 v，它们分别表示x方向和y方向的位移场

height, width = image.shape[:2]
step = 1  # 网格步长
y, x = np.mgrid[0:height:step, 0:width:step]  # 网格点坐标
print("x: ", x.shape)
# 示例形变场 (u, v)，用你实际的形变场替换这些数据
u = np.sin(np.pi * x / width) * 10  # X方向上的位移
v = np.cos(np.pi * y / height) * 10  # Y方向上的位移

# 根据形变场调整网格点位置
x_deformed = x + u
y_deformed = y + v

flow0 = sitk.GetArrayFromImage(sitk.ReadImage("/home/hzy/projects/MICCAI-24/Results_LPBA40_Test/ProExtension/save_image/S03/flow.nii.gz"))
flow_x = flow0[60, :, :, 0]  # x 方向的位移
flow_y = flow0[60, :, :, 1]  # y 方向的位移

print("flow_x: ", flow_x.shape)

x_deformed = x + flow_x
y_deformed = y + flow_y

# 绘制moving图像
fig, ax = plt.subplots()
ax.imshow(image, cmap='gray')

print(x_deformed.shape)
num=5  # 网格间隔
x_deformed = x_deformed[::num, ::num]
y_deformed = y_deformed[::num, ::num]
print(x_deformed.shape)


# 绘制变形后的网格
for i in range(x_deformed.shape[0]):
    ax.plot(x_deformed[i, :], y_deformed[i, :], color='magenta', lw=1)
for i in range(y_deformed.shape[1]):
    ax.plot(x_deformed[:, i], y_deformed[:, i], color='magenta', lw=1)

# 设置标题并显示
ax.set_title('Deformed Grid on Moving Image')
plt.axis("off")
plt.show()

