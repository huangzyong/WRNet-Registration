import os
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt

# ==========================================
# 1. 工具函数
# ==========================================
def read_nii(path):
    if not os.path.exists(path):
        print(f"Warning: File not found {path}")
        return None
    img = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(img).astype(np.float32)

def draw_deform_grid(ax, flow2d, step=10, color="white", lw=0.5, alpha=0.9):
    H, W = flow2d.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    nx = xx + flow2d[..., 0]
    ny = yy + flow2d[..., 1]

    for y in range(0, H, step):
        ax.plot(nx[y, :], ny[y, :], color=color, lw=lw, alpha=alpha)
    for x in range(0, W, step):
        ax.plot(nx[:, x], ny[:, x], color=color, lw=lw, alpha=alpha)

# ==========================================
# 2. 配置路径
# ==========================================
methods = {
    "Method_A": "/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave_NoWaveLetAndResdecoder/RDP_wave_NoWaveLetAndResdecoder_Jan16-00-58-24/visual_explanation",
    "Method_B": "/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave_NoWaveLetAndResdecoder_DWT/RDP_wave_NoWaveLetAndResdecoder_DWT_Mar30-22-37-26/visual_explanation",
    "Ours": "/home/hzy/Projects/MICCAI-25/Results_LPBA40/RDP_wave/RDP_wave_Jan10-11-11-17/visual_explanation",
    
}

sample_id = "S05"
save_path = f"imgs/{sample_id}_visualization.png"

# ==========================================
# 3. 主函数（关键修改版）
# ==========================================
def plot_comparison(sample_id):

    fig = plt.figure(figsize=(20, 5), dpi=300)

    # ===== 手动创建完全等尺寸 Axes =====
    axes = []
    n = 5
    # 极小边距
    left_margin = 0.002
    right_margin = 0.002
    bottom = 0.002
    top = 0.002

    # 极小间距
    gap = 0.002

    # 自动计算尺寸
    total_width = 1 - left_margin - right_margin - (n - 1) * gap
    ax_width = total_width / n
    ax_height = 1 - bottom - top  # 高度几乎铺满

    for i in range(n):
        left = left_margin + i * (ax_width + gap)
        ax = fig.add_axes([left, bottom, ax_width, ax_height])
        axes.append(ax)

    # ===== 数据读取 =====
    base_dir = methods["Ours"]
    fixed = read_nii(os.path.join(base_dir, f"{sample_id}_fixed.nii.gz"))
    moving = read_nii(os.path.join(base_dir, f"{sample_id}_moving.nii.gz"))

    mid_z = fixed.shape[0] // 2
    # mid_z = 60

    # ===== 统一尺寸基准（关键！）=====
    H, W = fixed[mid_z].shape

    def show_img(ax, img, cmap="gray", vmin=None, vmax=None):
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax,
                  extent=(0, W, H, 0))  # 统一坐标系
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_aspect('equal')

    # 1. Fixed
    fixed_sl = np.rot90(fixed[mid_z], 2)
    show_img(axes[0], fixed_sl, "gray")

    # 2. Moving
    moving_sl = np.rot90(moving[mid_z], 2)

    diff = np.abs(fixed_sl - moving_sl)

    show_img(axes[1], moving_sl, "gray")

    # 3-5 方法
    compare_keys = ["Method_A", "Method_B", "Ours"]

    for i, m_key in enumerate(compare_keys):
        ax = axes[i + 2]
        m_dir = methods[m_key]

        act = read_nii(os.path.join(m_dir, f"{sample_id}_feature_act.nii.gz"))
        if act.shape[0]<moving.shape[0]:
            from scipy.ndimage import zoom
            scale_factors = np.array(moving.shape) / np.array(act.shape)
            act = zoom(act, scale_factors, order=1)

            # 强制裁剪到完全一致（保险）
            act = act[:moving.shape[0], :moving.shape[1], :moving.shape[2]]

        flow = read_nii(os.path.join(m_dir, f"{sample_id}_flow.nii.gz"))

        if act is not None:
            act_sl = np.rot90(act[mid_z], 2)
            print("act: ", act_sl.max(), act_sl.min())
            if i==1:
                # act_sl = np.maximum(act_sl - 0.1, 0)  # s02
                act_sl = (act_sl - act_sl.min()) / (act_sl.max() - act_sl.min()) * 0.45  # s05
                
            show_img(ax, act_sl, cmap="jet", vmin=0, vmax=0.5)

        if flow is not None:
            sl_flow = flow[mid_z]
            fx = np.rot90(sl_flow[..., 0], 2)
            fy = np.rot90(sl_flow[..., 1], 2)

            draw_deform_grid(
                ax,
                np.stack([fx, fy], axis=-1),
                step=5,
                color="white",
                lw=0.9
            )

    # ===== 关闭坐标轴 =====
    for ax in axes:
        ax.axis('off')

    # ===== 保存（关键：不要 tight）=====
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved to {save_path}")


if __name__ == "__main__":
    plot_comparison(sample_id)