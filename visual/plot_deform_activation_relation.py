import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import os

def analyze_deformation_activation(deformation_path, activation1_path, activation2_path, activation3_path, idx):
    """
    分析形变大小与特征激活值的关系
    
    Parameters:
    deformation_path: 形变场路径
    activation1_path: 有小波变换的特征激活图路径
    activation2_path: 没有小波变换的特征激活图路径
    """
    
    # 读取数据
    print("读取形变场...")
    deformation = sitk.ReadImage(deformation_path)
    deformation_array = sitk.GetArrayFromImage(deformation)
    deformation_abs = np.abs(deformation_array)
    print(f"在最后一个维度求和（计算总形变大小）...")
    deformation_array = np.sum(deformation_abs, axis=-1)  # 得到 [144, 176, 144]
    
    print("读取特征激活图1（有小波变换）...")
    activation1 = sitk.ReadImage(activation1_path)
    activation1_array = sitk.GetArrayFromImage(activation1)
    
    print("读取特征激活图（有小波变换，onshotDWT）...")
    activation2 = sitk.ReadImage(activation2_path)
    activation2_array = sitk.GetArrayFromImage(activation2)
    activation2_array = np.maximum(activation2_array - 0.08, 0)

    print("读取特征激活图（无小波变换）...")
    activation3 = sitk.ReadImage(activation3_path)
    activation3_array = sitk.GetArrayFromImage(activation3)

    # 检查维度是否一致
    if deformation_array.shape != activation1_array.shape or deformation_array.shape != activation2_array.shape:
        print(f"警告：数据维度不一致")
        print(f"形变场维度: {deformation_array.shape}")
        print(f"激活图1维度: {activation1_array.shape}")
        print(f"激活图2维度: {activation2_array.shape}")
        
        # 如果维度不一致，需要处理（这里假设形变场是多通道的，特征图是单通道的）
        # 形变场通常是3通道（x,y,z方向）或4D（包含通道维度）
        if len(deformation_array.shape) == 4 and deformation_array.shape[0] == 3:
            # 计算形变大小（欧几里得范数）
            deformation_magnitude = np.sqrt(np.sum(deformation_array**2, axis=0))
            print("计算形变大小（欧几里得范数）...")
        elif len(deformation_array.shape) == 3:
            # 假设是单个通道的形变大小
            deformation_magnitude = np.abs(deformation_array)
            print("使用绝对值作为形变大小...")
        else:
            raise ValueError(f"无法处理的形变场维度: {deformation_array.shape}")
    else:
        # 如果维度一致，直接使用绝对值
        deformation_magnitude = np.abs(deformation_array)
        print("使用绝对值作为形变大小...")

    # mid_slice = activation2_array.shape[0] // 2
    mid_slice = idx  # s02:80 ; s05: 70; 
    deformation_magnitude = deformation_magnitude[mid_slice, :, :]
    activation1_array = activation1_array[mid_slice, :, :]
    activation2_array = activation2_array[mid_slice, :, :]
    activation3_array = activation3_array[mid_slice, :, :]
    
    # 展平所有像素
    print("展平数据...")
    flat_deformation = deformation_magnitude.flatten()
    flat_activation1 = activation1_array.flatten()
    flat_activation2 = activation2_array.flatten()
    flat_activation3 = activation3_array.flatten()
    
    # 去除NaN或inf值
    valid_mask = ~(np.isnan(flat_deformation) | np.isinf(flat_deformation) |
                   np.isnan(flat_activation1) | np.isinf(flat_activation1) |
                   np.isnan(flat_activation2) | np.isinf(flat_activation2) |
                   np.isnan(flat_activation3) | np.isinf(flat_activation3))
    
    flat_deformation = flat_deformation[valid_mask]
    flat_activation1 = flat_activation1[valid_mask]
    flat_activation2 = flat_activation2[valid_mask]
    flat_activation3 = flat_activation3[valid_mask]
    
    print(f"有效像素数: {len(flat_deformation)}")

    
    # 对形变大小进行排序，并获得排序索引
    sort_indices = np.argsort(flat_deformation)
    sorted_deformation = flat_deformation[sort_indices]
    sorted_activation1 = flat_activation1[sort_indices]
    sorted_activation2 = flat_activation2[sort_indices]
    sorted_activation3 = flat_activation3[sort_indices]
    
    # 为了平滑曲线，可以使用分箱（binning）方法
    n_bins = 60  # 将数据分成100个箱
    bin_edges = np.linspace(0, np.percentile(sorted_deformation, 99), n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    # 计算每个箱中的平均激活值
    bin_activation1 = []
    bin_activation2 = []
    bin_activation3 = []
    bin_deformation = []



    for i in range(len(bin_edges) - 1):
        mask = (sorted_deformation >= bin_edges[i]) & (sorted_deformation < bin_edges[i+1])
        
        if np.any(mask):  # 效率比 np.sum(mask) > 0 更高
            # 提取当前 bin 的数据
            act1 = sorted_activation1[mask]
            act2 = sorted_activation2[mask]
            act3 = sorted_activation3[mask]
            
            # 计算前 10% 对应的样本数量 (向上取整，确保至少为 1)
            n = len(act1)
            k = int(np.ceil(0.05 * n))
            
            # 分别对每个激活值数组进行降序排序并取前 k 个的平均值
            bin_activation1.append(np.mean(np.sort(act1)[::-1][:k]))
            bin_activation2.append(np.mean(np.sort(act2)[::-1][:k]))
            bin_activation3.append(np.mean(np.sort(act3)[::-1][:k]))
            
            bin_deformation.append(np.mean(sorted_deformation[mask]))
    
    # for i in range(len(bin_edges)-1):
    #     mask = (sorted_deformation >= bin_edges[i]) & (sorted_deformation < bin_edges[i+1])
    #     if np.sum(mask) > 0:
    #         bin_activation1.append(np.mean(sorted_activation1[mask]))
    #         bin_activation2.append(np.mean(sorted_activation2[mask]))
    #         bin_activation3.append(np.mean(sorted_activation3[mask]))
    #         bin_deformation.append(np.mean(sorted_deformation[mask]))
    
    # bin_deformation = np.array(bin_deformation)
    # bin_activation1 = np.array(bin_activation1)
    # bin_activation2 = np.array(bin_activation2)
    # bin_activation3 = np.array(bin_activation3)
    
    # 绘制折线图
    plt.figure(figsize=(8, 6))

    color1 = '#E38D8C'
    color2 = '#9AB8D4'
    
    # 使用分箱后的数据绘制平滑曲线
    plt.plot(bin_deformation, bin_activation1, 
             label='w/ WaveletBlock', 
             color='#ce5a5b', linewidth=2.5, alpha=0.99)
    plt.plot(bin_deformation, bin_activation2, 
             label='w/ One-shot DWT', 
             color='#e0b342', linewidth=2.5, alpha=0.99)

    plt.plot(bin_deformation, bin_activation3, 
             label='w/o DWT', 
             color='#2485bc', linewidth=2.5, alpha=0.99)
    
    
    plt.xlabel('Deformation Magnitude', fontsize=24)
    plt.ylabel('Feature Activation Value', fontsize=24)
    plt.tick_params(axis='x', labelsize=22)
    plt.tick_params(axis='y', labelsize=22)
    plt.legend(bbox_to_anchor=(0.5, 0.7), fontsize=18)
    plt.grid(True, alpha=0.3)

    
    plt.tight_layout()
    
    # 保存图片
    name = deformation_path.split('/')[-1][:3]

    print(name)
    output_path = os.path.join('/home/hzy/Projects/MICCAI-25/code/visual/imgs/',name+f'-{mid_slice}-plot.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"图片已保存至: {output_path}")
    
    plt.show()
    
    # 打印统计信息
    print("\n=== 统计信息 ===")
    print(f"形变大小范围: [{np.min(sorted_deformation):.4f}, {np.max(sorted_deformation):.4f}]")
    print(f"有小波变换的激活值范围: [{np.min(sorted_activation1):.4f}, {np.max(sorted_activation1):.4f}]")
    print(f"无小波变换的激活值范围: [{np.min(sorted_activation2):.4f}, {np.max(sorted_activation2):.4f}]")
    print(f"形变大小与有小波变换激活值的相关系数: {np.corrcoef(sorted_deformation, sorted_activation1)[0,1]:.4f}")
    print(f"形变大小与无小波变换激活值的相关系数: {np.corrcoef(sorted_deformation, sorted_activation2)[0,1]:.4f}")
    
    return sorted_deformation, sorted_activation1, sorted_activation2

# 定义文件路径

name = 'S05'
deformation_path = f"/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave/RDP_wave_Jan10-11-11-17/visual_explanation/{name}_flow.nii.gz"
activation1_path = f"/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave/RDP_wave_Jan10-11-11-17/visual_explanation/{name}_feature_act.nii.gz"
activation2_path = f"/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave_NoWaveLetAndResdecoder_DWT/RDP_wave_NoWaveLetAndResdecoder_DWT_Mar30-22-37-26/visual_explanation/{name}_feature_act.nii.gz"
activation3_path = f"/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave_NoWaveLetAndResdecoder/RDP_wave_NoWaveLetAndResdecoder_Jan16-00-58-24/visual_explanation/{name}_feature_act.nii.gz"

# 执行分析
try:
    sorted_deformation, sorted_activation1, sorted_activation2 = analyze_deformation_activation(
        deformation_path, activation1_path, activation2_path, activation3_path, idx=118
    )
except Exception as e:
    print(f"分析过程中出现错误: {e}")
    print("请检查文件路径和格式是否正确")