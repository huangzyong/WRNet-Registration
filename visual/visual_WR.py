import os
import glob
import SimpleITK as sitk
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 配置参数
# ==========================================
# NIfTI 文件所在目录
nifti_dir = "/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave_NoWaveLetAndResdecoder/RDP_wave_NoWaveLetAndResdecoder_Jan16-00-58-24/visual_explanation"
WR_nifti_dir = "/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave/RDP_wave_Jan10-11-11-17/visual_explanation"
oneshot_dir = "/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave_NoWaveLetAndResdecoder_DWT/RDP_wave_NoWaveLetAndResdecoder_DWT_Mar30-22-37-26/visual_explanation"

# 获取所有样本的ID（假设文件命名格式为 {sample_id}_moving.nii.gz）
moving_files = glob.glob(os.path.join(nifti_dir, "*_moving.nii.gz"))
sample_ids = [os.path.basename(f).replace("_moving.nii.gz", "") for f in moving_files]

print(f"找到 {len(sample_ids)} 个样本: {sample_ids}")

# ==========================================
# 可视化函数
# ==========================================
def visualize_sample(sample_id, save_fig=True):
    """
    可视化单个样本的 fixed, moving, feature, warped, grad 图像的中间切片
    """
    print(f"正在处理样本: {sample_id}")
    
    # 构建文件路径
    fixed_path = os.path.join(nifti_dir, f"{sample_id}_fixed.nii.gz")
    moving_path = os.path.join(nifti_dir, f"{sample_id}_moving.nii.gz")
    WR_feature_path = os.path.join(WR_nifti_dir, f"{sample_id}_feature_act.nii.gz")
    feature_path = os.path.join(nifti_dir, f"{sample_id}_feature_act.nii.gz")
    grad_path = os.path.join(nifti_dir, f"{sample_id}_diff.nii.gz")
    
    # 检查文件是否存在
    paths = [fixed_path, moving_path, WR_feature_path, feature_path, grad_path]
    names = ["fixed", "moving", "feature", "warped", "grad"]
    
    for path, name in zip(paths, names):
        if not os.path.exists(path):
            print(f"警告: {name} 文件不存在: {path}")
            return
    
    # 读取 NIfTI 文件
    fixed_img = sitk.ReadImage(fixed_path)
    moving_img = sitk.ReadImage(moving_path)
    feature_img = sitk.ReadImage(WR_feature_path)
    warped_img = sitk.ReadImage(feature_path)
    grad_img = sitk.ReadImage(grad_path)
    
    # 转换为 numpy 数组
    fixed_data = sitk.GetArrayFromImage(fixed_img)
    moving_data = sitk.GetArrayFromImage(moving_img)
    feature_data = sitk.GetArrayFromImage(feature_img)
    warped_data = sitk.GetArrayFromImage(warped_img)
    # grad_data = sitk.GetArrayFromImage(grad_img)
    grad_data = np.abs(fixed_data - moving_data)
    
    # 获取中间切片索引 (Z轴)
    mid_slice = fixed_data.shape[0] // 2
    
    # 提取中间切片
    fixed_slice = fixed_data[mid_slice, :, :]
    moving_slice = moving_data[mid_slice, :, :]
    feature_slice = feature_data[mid_slice, :, :]
    warped_slice = warped_data[mid_slice, :, :]
    grad_slice = grad_data[mid_slice, :, :]

    if sample_id=='S06':
        warped_slice = ((warped_slice-warped_slice.min()) / (warped_slice.max()-warped_slice.min())) * 0.4
    # 创建图形
    fig, axes = plt.subplots(1, 4, figsize=(15, 5))
    
    # 图像列表和标题
    slices = [fixed_slice, moving_slice, feature_slice, warped_slice]
    titles = ["Fixed Image", "Moving Image", "Feature Activation", "Warped Image"]
    cmaps = ["gray", "gray", "jet", "jet"]
    
    for i, (slice_data, title, cmap) in enumerate(zip(slices, titles, cmaps)):
        # 旋转图像（如果需要）
        slice_display = np.rot90(slice_data, 2)
        # slice_display = slice_data  # 如果不旋转，直接使用
        if cmap == "jet":
            im = axes[i].imshow(slice_display, cmap=cmap, vmin=0.0, vmax=0.5)
        else:
            im = axes[i].imshow(slice_display, cmap=cmap)
        # axes[i].set_title(f"{title} ({sample_id})")
        axes[i].axis('off')
        
        # # 为 jet 图像添加 colorbar
        # if cmap == "jet":
        # plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04, aspect=40)
    
    # plt.tight_layout()
    plt.subplots_adjust(wspace=0.03, hspace=0)  # wspace 控制水平间距，hspace 控制垂直间距
    save_path = os.path.join('/home/hzy/Projects/MICCAI-25/code/visual/imgs/', f"{sample_id}_visualization.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"可视化已保存: {save_path}")

    plt.close()

# ==========================================
# 可视化所有样本或指定样本
# ==========================================
def visualize_all_samples():
    """可视化所有样本"""
    for sample_id in sample_ids:
        visualize_sample(sample_id)
        print("-" * 50)


# ==========================================
# 主程序
# ==========================================
if __name__ == "__main__":
    print("=" * 50)
    print("NIfTI 文件可视化")
    print(f"数据目录: {nifti_dir}")
    print("=" * 50)
    
    # 选项1: 可视化所有样本
    visualize_all_samples()
    
    
    print("\n所有可视化完成！")