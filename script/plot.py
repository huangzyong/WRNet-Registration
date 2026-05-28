import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def get_data(txt_file, line_begin, line_end):
    DSC = []
    HD = []
    ASD = []
    with open(txt_file, 'r') as file:
        lines = file.readlines()
    # 处理每一行
    for i in range(line_begin, line_end):
        dsc = lines[i].strip().split(':')[-3][:-3]
        DSC.append(float(dsc))
        hd = lines[i].strip().split(':')[-2][:-3]
        HD.append(float(hd))
        asd = lines[i].strip().split(':')[-1]
        ASD.append(float(asd))
    return DSC, HD, ASD

def violin_plot(df_dsc, df_hd, df_asd, row, col, num):
    metrics = ['DSC', 'HD95', 'ASSD']
    lpba_list = [df_dsc, df_hd, df_asd]
    for i, data in enumerate(lpba_list):
        plt.subplot(row, col, num+i)
        violins = plt.violinplot(data, showmeans=True, widths=0.55, bw_method=0.25)
        # 设置线条颜色和宽度
        for partname in ('cbars','cmins','cmaxes','cmeans','cmedians'):
            try:
                vp = violins[partname]
                vp.set_edgecolor('black')
                vp.set_linewidth(0.5)
                # vp.set_alpha(0.1)
            except:
                continue
        # 自定义小提琴颜色
        for j, pc in enumerate(violins['bodies']):
            pc.set_facecolor(palette[j])
        if i==0:
            plt.title(metrics[i]+"\u2191")
        else:
            plt.title(metrics[i]+"\u2193")
        plt.yticks(fontsize=10)
        plt.grid(which='both', linestyle='--', linewidth=0.5, alpha=0.5)
        position = np.arange(1, len(model_names) + 1)
        labels = [name for name in  model_names]
        plt.xticks(position, labels)
        if num+i==1:
            plt.ylabel('(a)    ', fontsize=14, rotation=0)
        elif num+i==4:
            plt.ylabel('(b)    ', fontsize=14, rotation=0)
        elif num+i==7:
            plt.ylabel('(c)    ', fontsize=14, rotation=0)
        elif num+i==10:
            plt.ylabel('(d)    ', fontsize=14, rotation=0)


# LPBA40
# 自定义五个数组
dsc_our = [0.71491832, 0.72777771, 0.72511351, 0.73552872, 0.74543251, 0.74082279, 0.74113307, 0.74436616, 0.72253330]
hd_our = [5.37111959, 5.34474378, 5.45779578, 5.03148546, 4.71350214, 5.28066001, 4.58626806, 5.08489292, 5.33291586]
asd_our = [1.54602317, 1.47210095, 1.50758127, 1.44717578, 1.33387687, 1.41208593, 1.37860502, 1.44877935, 1.49668645]

# vm
dsc_vm = [0.60609808, 0.65993173, 0.66538448, 0.67278974, 0.68031621, 0.65637662, 0.70389381, 0.66752691, 0.64050757]
hd_vm = [6.85198515, 6.16531281, 6.05634688, 5.77579222, 5.69188584, 6.34728201, 4.87429918, 6.51292203, 6.09149245]
asd_vm = [2.17617174, 1.89533736, 1.81558250, 1.82228838, 1.75810765, 1.84534152, 1.57385334, 1.89417586, 1.94472647]

# prnet
dsc_prnet = [0.65572280, 0.68583087, 0.70072327, 0.70154887, 0.71065797, 0.69000269, 0.71949794, 0.70407905, 0.66369421]
hd_prnet = [6.18076332, 5.81337381, 5.62926990, 5.40558044, 5.19120182, 5.86022111, 4.87570261, 5.72162638, 6.05663701]
asd_prnet = [1.90788047, 1.73656257, 1.65401628, 1.66263131, 1.59206578, 1.68691235, 1.51735200, 1.67671667, 1.85622585]

# pcnet
dsc_pcnet = [0.68724720, 0.70853919, 0.72241191, 0.72211897, 0.74152360, 0.71950984, 0.73176096, 0.72408409, 0.70955227]
hd_pcnet = [5.95669774, 5.51010981, 5.43681013, 5.20416728, 4.79683336, 5.62928097, 4.81501677, 5.46841540, 5.45648672]
asd_pcnet = [1.72987401, 1.60913981, 1.53035808, 1.54718657, 1.40554514, 1.53031267, 1.43809881, 1.56274543, 1.59883342]

# modeT
dsc_modeT = [0.68499818, 0.70658737, 0.71682404, 0.71954573, 0.73622639, 0.71918680, 0.73014107, 0.72011984, 0.71534601]
hd_modeT = [5.79568991, 5.55506753, 5.36654705, 5.14227291, 4.73264119, 5.52282506, 4.68090910, 5.45982487, 5.33955006]
asd_modeT = [1.69954736, 1.59580819, 1.52450766, 1.51891121, 1.40117922, 1.52212335, 1.43314186, 1.60107033, 1.54889715]

# pivit
dsc_pivit = [0.68431968, 0.69025977, 0.70461691, 0.70715226, 0.72295048, 0.71342875, 0.71618310, 0.71030756, 0.70301668]
hd_pivit = [5.69404969, 5.69576424, 5.50358673, 5.30218804, 4.79960128, 5.47925350, 4.88685400, 5.42367928, 5.37137354]
asd_pivit = [1.70229993, 1.70605909, 1.63400225, 1.60277189, 1.49195722, 1.54842042, 1.53611891, 1.62618533, 1.60998697]


# 将数组组合成DataFrame
df_dsc = pd.DataFrame({'VM': dsc_vm,
                   'PIViT': dsc_pivit,
                   'PRNet': dsc_prnet,
                   'PCNet': dsc_pcnet,
                   'ModeT': dsc_modeT,
                   'Ours': dsc_our})

df_hd = pd.DataFrame({'VM': hd_vm,
                   'PIViT': hd_pivit,
                   'PRNet': hd_prnet,
                   'PCNet': hd_pcnet,
                   'ModeT': hd_modeT,
                   'Ours': hd_our})

df_asd = pd.DataFrame({'VM': asd_vm,
                   'PIViT': asd_prnet,
                   'PRNet': asd_prnet,
                   'PRNet': asd_prnet,
                   'PCNet': asd_pcnet,
                   'ModeT': asd_modeT,
                   'Ours': asd_our})


# 使用seaborn绘制小提琴图
# palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
model_names = ['VM', 'PIViT', 'PRNet', 'PCNet', 'ModeT', 'Ours']

plt.figure(figsize=(14, 18))
violin_plot(df_dsc, df_hd, df_asd, 4, 3, 1)


# OASOS
# 读取txt文件的所有行并存储在一个列表中 our
file_our = '/home/hzy/projects/MICCAI-24/Results_OASIS_Test/ProExtension/log.txt'
file_ModeT = '/home/hzy/projects/MICCAI-24/Test_Result_OASIS/ModeT/log.txt'
file_PCNet = '/home/hzy/projects/MICCAI-24/Test_Result_OASIS/PCNet/log.txt'
file_PRNet = '/home/hzy/projects/MICCAI-24/Test_Result_OASIS/PRNet/log.txt'
file_PIViT = '/home/hzy/projects/MICCAI-24/Test_Result_OASIS/PIViT/log.txt'
file_VM = '/home/hzy/projects/MICCAI-24/Test_Result_OASIS/PRNet/log.txt'
dsc_our, hd_our, asd_our = get_data(file_our, 1, 34)
dsc_modeT, hd_modeT, asd_modeT = get_data(file_ModeT, 1, 34)
dsc_pcnet, hd_pcnet, asd_pcnet = get_data(file_PCNet, 1, 34)
dsc_prnet, hd_prnet, asd_prnet = get_data(file_PRNet, 1, 34)
dsc_pivit, hd_pivit, asd_pivit = get_data(file_PIViT, 1, 34)
dsc_vm, hd_vm, asd_vm = get_data(file_VM, 1, 34)

# 将数组组合成DataFrame
df_dsc = pd.DataFrame({'VM': dsc_vm, 'PIViT': dsc_pivit, 'PRNet': dsc_prnet, 'PCNet': dsc_pcnet, 'ModeT': dsc_modeT, 'Ours': dsc_our})
df_hd = pd.DataFrame({'VM': hd_vm, 'PIViT': hd_pivit, 'PRNet': hd_prnet, 'PCNet': hd_pcnet, 'ModeT': hd_modeT, 'Ours': hd_our})
df_asd = pd.DataFrame({'VM': asd_vm, 'PIViT': asd_prnet, 'PRNet': asd_prnet, 'PRNet': asd_prnet, 'PCNet': asd_pcnet, 'ModeT': asd_modeT, 'Ours': asd_our})
violin_plot(df_dsc, df_hd, df_asd, 4, 3, 4)
 
# Lung CT
# 读取txt文件的所有行并存储在一个列表中 our
file_our = '/home/hzy/projects/MICCAI-24/Results_L2R_Test/ProExtension/log.txt'
file_ModeT = '/home/hzy/projects/MICCAI-24/Results_L2R_Test/ModeT/log.txt'
file_PCNet = '/home/hzy/projects/MICCAI-24/Results_L2R_Test/PCNet/log.txt'
file_PRNet = '/home/hzy/projects/MICCAI-24/Results_L2R_Test/PRNet/log.txt'
file_PIViT = '/home/hzy/projects/MICCAI-24/Results_L2R_Test/PiViT/log.txt'
file_VM = '/home/hzy/projects/MICCAI-24/Results_L2R_Test/Unet/log.txt'
dsc_our, hd_our, asd_our = get_data(file_our, 1, 11)
dsc_modeT, hd_modeT, asd_modeT = get_data(file_ModeT, 1, 11)
dsc_pcnet, hd_pcnet, asd_pcnet = get_data(file_PCNet, 1, 11)
dsc_prnet, hd_prnet, asd_prnet = get_data(file_PRNet, 1, 11)
dsc_pivit, hd_pivit, asd_pivit = get_data(file_PIViT, 1, 11)
dsc_vm, hd_vm, asd_vm = get_data(file_VM, 1, 11)

# 将数组组合成DataFrame
df_dsc = pd.DataFrame({'VM': dsc_vm, 'PIViT': dsc_pivit, 'PRNet': dsc_prnet, 'PCNet': dsc_pcnet, 'ModeT': dsc_modeT, 'Ours': dsc_our})
df_hd = pd.DataFrame({'VM': hd_vm, 'PIViT': hd_pivit, 'PRNet': hd_prnet, 'PCNet': hd_pcnet, 'ModeT': hd_modeT, 'Ours': hd_our})
df_asd = pd.DataFrame({'VM': asd_vm, 'PIViT': asd_prnet, 'PRNet': asd_prnet, 'PRNet': asd_prnet, 'PCNet': asd_pcnet, 'ModeT': asd_modeT, 'Ours': asd_our})
violin_plot(df_dsc, df_hd, df_asd, 4, 3, 7)

# Abdomen CT->MR
# 读取txt文件的所有行并存储在一个列表中 our
file_our = '/home/hzy/projects/MICCAI-24/Results_MRCT_Test(CT2MR)/ProExtension/log.txt'
file_ModeT = '/home/hzy/projects/MICCAI-24/Results_MRCT_Test(CT2MR)/ModeT/log.txt'
file_PCNet = '/home/hzy/projects/MICCAI-24/Results_MRCT_Test(CT2MR)/PCNet/log.txt'
file_PRNet = '/home/hzy/projects/MICCAI-24/Results_MRCT_Test(CT2MR)/PRNet/log.txt'
file_PIViT = '/home/hzy/projects/MICCAI-24/Results_MRCT_Test(CT2MR)/PIViT/log.txt'
file_VM = '/home/hzy/projects/MICCAI-24/Results_MRCT_Test(CT2MR)/VM/log.txt'
dsc_our, hd_our, asd_our = get_data(file_our, 1, 7)
dsc_modeT, hd_modeT, asd_modeT = get_data(file_ModeT, 1, 7)
dsc_pcnet, hd_pcnet, asd_pcnet = get_data(file_PCNet, 1, 7)
dsc_prnet, hd_prnet, asd_prnet = get_data(file_PRNet, 1, 7)
dsc_pivit, hd_pivit, asd_pivit = get_data(file_PIViT, 1, 7)
dsc_vm, hd_vm, asd_vm = get_data(file_VM, 1, 7)
print(dsc_vm)

# 将数组组合成DataFrame
df_dsc = pd.DataFrame({'VM': dsc_vm, 'PIViT': dsc_pivit, 'PRNet': dsc_prnet, 'PCNet': dsc_pcnet, 'ModeT': dsc_modeT, 'Ours': dsc_our})
df_hd = pd.DataFrame({'VM': hd_vm, 'PIViT': hd_pivit, 'PRNet': hd_prnet, 'PCNet': hd_pcnet, 'ModeT': hd_modeT, 'Ours': hd_our})
df_asd = pd.DataFrame({'VM': asd_vm, 'PIViT': asd_prnet, 'PRNet': asd_prnet, 'PRNet': asd_prnet, 'PCNet': asd_pcnet, 'ModeT': asd_modeT, 'Ours': asd_our})
violin_plot(df_dsc, df_hd, df_asd, 4, 3, 10)



# 显示图形
plt.show()
plt.savefig('imgs/violin.png', dpi=300, bbox_inches='tight')

# 显示图形
plt.show()
plt.savefig('imgs/violin.pdf', dpi=300, bbox_inches='tight')
