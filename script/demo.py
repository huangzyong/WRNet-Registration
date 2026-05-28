import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import map_coordinates

def load_landmarks(csv_path):
    return pd.read_csv(csv_path).values  # (N, 3)  (x, y, z)

def load_deformation_field(nii_path):
    sitk_image = sitk.ReadImage(nii_path)
    deformation_field = sitk.GetArrayFromImage(sitk_image)  # (D, H, W, 3)

    # 确保形变场维度为 (3, H, W, D)
    deformation_field = np.transpose(deformation_field, (3, 1, 2, 0))

    # 适配目标尺寸 (3, 192, 192, 208)
    new_deformation_field = np.zeros((3, 192, 192, 208))
    new_deformation_field[:, :, :, 44:140] = deformation_field

    return new_deformation_field

def interpolate_deformation(deformation_field, points):
    """
    对形变场进行三线性插值，获取每个点的形变向量
    """
    D, H, W = deformation_field.shape[1:]  # 形变场尺寸
    coords = np.array([points[:, 0], points[:, 1], points[:, 2]])  # (3, N)

    # 确保点在合法索引范围内
    coords[0] = np.clip(coords[0], 0, H - 1)
    coords[1] = np.clip(coords[1], 0, W - 1)
    coords[2] = np.clip(coords[2], 0, D - 1)

    # 三线性插值
    displacement_x = map_coordinates(deformation_field[0], coords, order=1, mode='nearest')
    displacement_y = map_coordinates(deformation_field[1], coords, order=1, mode='nearest')
    displacement_z = map_coordinates(deformation_field[2], coords, order=1, mode='nearest')

    return np.vstack([displacement_x, displacement_y, displacement_z]).T  # (N, 3)

def transform_points(points, deformation_field):
    """
    通过形变场变换点的位置
    """
    interpolated_displacement = interpolate_deformation(deformation_field, points)
    transformed_points = points - interpolated_displacement  # 直接加形变向量
    return transformed_points

def compute_tre(fixed_landmarks, transformed_landmarks):
    """
    计算目标配准误差 (TRE)
    """
    tre_values = np.linalg.norm(fixed_landmarks - transformed_landmarks, axis=1)
#     tre_values = np.sqrt(np.sum((fixed_landmarks - transformed_landmarks)**2, axis=1))
    return np.mean(tre_values), tre_values  # 返回均值和所有点的误差

# ========== 主程序 ==========
items = ['LungCT_0001', 'LungCT_0002', 'LungCT_0003', 'LungCT_0021', 'LungCT_0022', 'LungCT_0023', 'LungCT_0024', 'LungCT_0025', 'LungCT_0026', 'LungCT_0027']
model_1 = '/home/hzy/Projects/MICCAI-25/Results_L2R/Compare/LGANet_Mar07-05-10-38'
model_2 = '/home/hzy/Projects/MICCAI-25/Results_L2R/Compare/RDP_Mar06-05-16-05'
model_3 = '/home/hzy/Projects/MICCAI-25/Results_L2R/Compare/GM_Mar06-07-59-24'
model_4 = '/home/hzy/Projects/MICCAI-25/Results_L2R/Compare/CorrMLP_Mar06-09-02-26'
model_5 = '/home/hzy/Projects/MICCAI-25/Results_L2R/Compare/ModeT_Mar06-06-25-25'
model_6 = '/home/hzy/Projects/MICCAI-25/Results_L2R/Compare/PCNet_Mar06-06-13-45'
model_7 = '/home/hzy/Projects/MICCAI-25/Results_L2R/Compare/PRNetplusplus_Mar06-07-57-45'
model_8 = '/home/hzy/Projects/MICCAI-25/Results_L2R/Compare/Pivit_Mar06-05-16-37'
model_9 = '/home/hzy/Projects/MICCAI-25/Results_L2R/Compare/VM_Mar06-05-14-41'

models = [model_1, model_2, model_3, model_4, model_5, model_6, model_7, model_8, model_9]
model_names = ['VM', 'PIViT', 'PRNet++', 'PCNet', 'ModeT', 'CorrMLP', 'GM', 'RDP', 'Ours']

for i, model in enumerate(models):
    TRE = []
    for item in items:
        # 1. 读取 landmarks
        fixed_landmarks = load_landmarks(f"/home/hzy/Projects/MICCAI-25/data/L2R/keypointsTs/{item}_0000.csv")
        moving_landmarks = load_landmarks(f"/home/hzy/Projects/MICCAI-25/data/L2R/keypointsTs/{item}_0001.csv")

        # 2. 只选取前100个点
        num = 100
        fixed_landmarks = fixed_landmarks[:num]
        moving_landmarks = moving_landmarks[:num]

        # 3. 读取形变场
        deformation_field = load_deformation_field(f"{model}/test_results/save_image/{item}/flow.nii.gz")

        # 4. 计算变换后的点
        transformed_landmarks = transform_points(moving_landmarks, deformation_field)

        # 5. 计算 TRE
        mean_tre_after, tre_values_after = compute_tre(fixed_landmarks, transformed_landmarks)
        TRE.append(mean_tre_after)
        
    print(f"{model_names[8-i]} = {np.mean(TRE), np.std(TRE)}")
#     print(f"{model_names[8-i]}: Mean TRE (变换后点): {np.mean(TRE):.4f} mm")
