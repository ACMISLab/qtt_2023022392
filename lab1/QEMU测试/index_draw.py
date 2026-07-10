import os
import glob
import pandas as pd
import numpy as np
import ast
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.font_manager import FontProperties
import seaborn as sns
from typing import Dict, List, Any, Tuple, Optional
import logging
import time

# 设置Matplotlib和Seaborn的中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 设置seaborn样式和调色板
sns.set_style("whitegrid")
sns.set_palette("husl")

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def setup_chinese_font():
    """设置中文字体支持"""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False

def save_figure_multiple_formats(fig, base_filename: str, output_dir: str, 
                                formats: List[str] = ['png', 'pdf', 'eps', 'svg']):
    """
    保存图表为多种格式，支持学术论文常用的矢量格式
    
    Args:
        fig: matplotlib图表对象
        base_filename: 基础文件名（不含扩展名）
        output_dir: 输出目录
        formats: 要保存的格式列表
                支持格式：png, pdf, eps, svg, ps, emf(需要额外库), wmf(需要额外库)
    """
    for fmt in formats:
        filename = f"{base_filename}.{fmt}"
        filepath = os.path.join(output_dir, filename)
        
        try:
            if fmt == 'png':
                fig.savefig(filepath, dpi=300, bbox_inches='tight', 
                           facecolor='white', edgecolor='none')
            elif fmt in ['pdf', 'eps', 'svg', 'ps']:
                fig.savefig(filepath, format=fmt, bbox_inches='tight', 
                           facecolor='white', edgecolor='none')
            elif fmt in ['emf', 'wmf']:
                # EMF和WMF格式需要额外的库支持，这里提供基本实现
                logger.warning(f"{fmt.upper()}格式需要额外的库支持，尝试保存为PDF格式")
                pdf_filepath = filepath.replace(f'.{fmt}', '.pdf')
                fig.savefig(pdf_filepath, format='pdf', bbox_inches='tight', 
                           facecolor='white', edgecolor='none')
                logger.info(f"已保存为PDF格式: {pdf_filepath}")
                continue
            else:
                logger.warning(f"不支持的格式: {fmt}")
                continue
                
            logger.info(f"{fmt.upper()}图片已保存到: {filepath}")
            
        except Exception as e:
            logger.error(f"保存{fmt.upper()}格式时出错: {str(e)}")
            # 如果保存失败，尝试保存为PDF格式作为备选
            if fmt != 'pdf':
                try:
                    pdf_filepath = filepath.replace(f'.{fmt}', '.pdf')
                    fig.savefig(pdf_filepath, format='pdf', bbox_inches='tight', 
                               facecolor='white', edgecolor='none')
                    logger.info(f"备选方案：已保存为PDF格式: {pdf_filepath}")
                except:
                    logger.error(f"备选PDF保存也失败")

# 定义数据集和架构
DATASETS = ["SIFT1M", "GloVe1M", "NYTimes", "DEEP1M", "GIST1M"]
ARCHITECTURES = ["x86", "arm", "risc-v"]
ARCH_LABELS = {"x86": "x86", "arm": "ARM", "risc-v": "RISC-V"}
# 使用seaborn颜色
COLORS = {
    "x86": sns.color_palette("husl", 8)[0], 
    "arm": sns.color_palette("husl", 8)[1], 
    "risc-v": sns.color_palette("husl", 8)[2]
}
CONCURRENT_OPTIONS = [1]
# 总内存大小（GB）
TOTAL_MEMORY_GB = 32

# 定义不同索引类型的阶段和对应函数（扁平化的函数列表）
INDEX_PHASES = {
    "IVF-Flat": {
        "添加阶段": [
            "IvfflatBuildCallback", "IvfflatCreateList", "ReadBuffer", "LockBuffer", 
            "PageGetItem", "PageAddItem", "IvfflatInsertTuple", "IvfflatFormIndexValue", 
            "FunctionCall2Coll", "IvfflatUpdateList", "vector_l2_squared_distance", "BuildCallback",
            "copy_page_from_iter_atomic", "clear_page_erms", "_raw_spin_unlock_irqrestore",             "AdvanceXLInsertBuffer"
        ]
    },
}

def plot_grouped_bar(plot_df: pd.DataFrame, 
                    x_label: str,
                    y_label: str, 
                    title: str, 
                    y_column: str,
                    fig_size: Tuple[int, int] = (14, 8)) -> None:
    """
    绘制分组柱状图的通用函数
    
    Args:
        plot_df: 包含绘图数据的DataFrame，必须包含'Dataset'、'Architecture'、'Index Type'和y_column列
        x_label: x轴标签
        y_label: y轴标签
        title: 图表标题
        y_column: y轴数据列名
        fig_size: 图表大小
    """
    # 检查是否有足够的数据绘图
    if plot_df.empty:
        st.warning(f"没有足够的数据来绘制{title}")
        return
    
    # 获取所有唯一的索引类型
    index_types = plot_df['Index Type'].unique()
    
    # 如果只有一种索引类型，则在标题中加上索引类型
    if len(index_types) == 1:
        title = f"{title} - {index_types[0]}"
    
    # 绘制图表
    fig, ax = plt.subplots(figsize=fig_size)
    
    # 为每个数据集设置x轴位置
    datasets = plot_df['Dataset'].unique()
    x_positions = np.arange(len(datasets))
    
    # 确保架构顺序一致：x86、ARM、RISC-V
    ordered_archs = ["x86", "ARM", "RISC-V"]
    
    # 获取所有唯一的索引类型
    index_types = plot_df['Index Type'].unique()
    
    # 计算每个数据集的柱状图数量
    n_bars = len(ordered_archs) * len(index_types)
    width = 0.8 / n_bars  # 柱状图宽度
    
    # 创建图例句柄和标签列表
    legend_handles = []
    legend_labels = []
    
    # 绘制分组柱状图，按照固定的架构顺序
    bar_index = 0
    for idx_type in index_types:
        for arch in ordered_archs:
            # 筛选数据
            mask = (plot_df['Architecture'] == arch) & (plot_df['Index Type'] == idx_type)
            if not any(mask):
                bar_index += 1
                continue
                
            data_subset = plot_df[mask]
            
            # 为每个数据集找到对应的数据
            for j, dataset in enumerate(datasets):
                dataset_data = data_subset[data_subset['Dataset'] == dataset]
                if dataset_data.empty:
                    continue
                    
                # 计算柱子位置
                bar_position = x_positions[j] + (bar_index - n_bars/2 + 0.5) * width
                
                # 获取y轴数据值
                y_value = dataset_data[y_column].iloc[0]
                
                # 设置颜色 - 根据架构使用固定颜色
                arch_key = f"qemu_{arch.lower().replace('-', '')}"
                color = COLORS.get(arch_key, "gray")
                
                # 绘制柱状图
                bar = ax.bar(bar_position, y_value, width, 
                          color=color, alpha=0.8)
                
                # 在柱子上方显示数值
                ax.text(bar_position, y_value, f'{y_value:.2f}', 
                       ha='center', va='bottom', fontsize=9)
                
                # 为每种架构和索引类型的组合添加图例项
                legend_key = f"{arch}-{idx_type}"
                if legend_key not in legend_labels:
                    legend_handles.append(plt.Rectangle((0,0), 1, 1, color=color, alpha=0.8))
                    legend_labels.append(legend_key)
            
            bar_index += 1
    
    # 设置x轴刻度和标签
    ax.set_xticks(x_positions)
    ax.set_xticklabels(datasets, fontsize=15)
    
    # 设置y轴标签
    ax.set_ylabel(y_label, fontsize=17)
    ax.set_xlabel(x_label, fontsize=17)
    
    # 设置图表标题
    ax.set_title(title, fontsize=20)

    # 获取当前y轴的范围
    y_min, y_max = ax.get_ylim()
    # 设置y轴下限为0，上限为当前最大值的115%
    ax.set_ylim(0, y_max * 1.15)
    
    # 添加图例，放在左上角，并格式化图例标签
    # 将标签从 "架构-索引类型" 格式化为 "架构 (索引类型)"
    formatted_labels = [f"{label.split('-')[0]} ({label.split('-')[1]})" for label in legend_labels]
    ax.legend(legend_handles, formatted_labels, fontsize=12, loc='upper left', ncol=2)
    
    # 移除网格线
    ax.grid(False)
    
    # 显示图表
    st.pyplot(fig)

def plot_build_time(df: pd.DataFrame):
    """
    绘制索引构建时间柱状图
    
    Args:
        df: 包含所有构建时间数据的DataFrame，至少包含'架构', '数据集', 'Index Type', 'time'列
    """
    st.subheader("索引构建时间比较")
    
    # 检查数据
    if df.empty:
        st.warning("没有足够的数据绘制图表")
        return
    
    # 准备绘图数据
    plot_df = df.copy()
    plot_df.rename(columns={'time': 'Total Time (s)'}, inplace=True)
    
    # 确保必要的列存在
    required_cols = ['架构', '数据集', 'Index Type', 'Total Time (s)']
    if not all(col in plot_df.columns for col in required_cols):
        st.error(f"数据缺少必要的列: {required_cols}")
        return
    
    # 重命名列以匹配plot_grouped_bar的要求
    plot_df.rename(columns={
        '架构': 'Architecture',
        '数据集': 'Dataset'
    }, inplace=True)
    
    # 确保架构顺序一致：x86、ARM、RISC-V
    ordered_archs = ["x86", "ARM", "RISC-V"]
    
    # 获取所有唯一的索引类型
    index_types = plot_df['Index Type'].unique()
    
    # 创建png目录（如果不存在）- 修正到论文工作目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    png_dir = os.path.join(script_dir, '论文工作', 'png')
    if not os.path.exists(png_dir):
        os.makedirs(png_dir)
    
    # 为每个索引类型创建单独的图表
    for idx_type in index_types:
        # 筛选当前索引类型的数据
        idx_df = plot_df[plot_df['Index Type'] == idx_type]
        if idx_df.empty:
            continue
        
        # 显示调试信息（已移除）
        
        # 创建图表 - 使用学术论文标准格式
        st.subheader(f"索引类型: {idx_type}")
        setup_chinese_font()  # 设置中文字体支持
        fig, ax = plt.subplots(figsize=(10, 6))  # 标准学术论文图片尺寸
        
        # 为每个数据集设置x轴位置
        datasets = idx_df['Dataset'].unique()
        x_positions = np.arange(len(datasets))
        
        # 计算每个数据集的柱状图数量
        n_bars = len(ordered_archs)
        width = 0.25  # 标准柱状图宽度
        
        # 绘制分组柱状图，按照固定的架构顺序
        for i, arch in enumerate(ordered_archs):
            # 筛选数据 - 精确匹配架构名称
            data_subset = idx_df[idx_df['Architecture'] == arch]
            if data_subset.empty:
                continue
            
            # 提取数据值并转换为千秒
            values = []
            for dataset in datasets:
                dataset_data = data_subset[data_subset['Dataset'] == dataset]
                if not dataset_data.empty:
                    values.append(dataset_data['Total Time (s)'].iloc[0] / 1000)  # 转换为千秒
                else:
                    values.append(0)
            
            # 计算柱子位置
            bar_positions = x_positions + (i - 1) * width
            
            # 设置颜色 - 使用与qemu_index_draw.py相同的颜色方案
            color = sns.color_palette("husl", 3)[i]
            
            # 绘制柱状图
            bars = ax.bar(bar_positions, values, width, 
                         color=color, alpha=0.8, label=arch,
                         edgecolor='black', linewidth=0.5)  # 添加边框
            
            # 移除数值显示
            # for bar, value in zip(bars, values):
            #     if value > 0:
            #         ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
            #                f'{value:.0f}', ha='center', va='bottom', 
            #                fontsize=14, fontweight='bold')
        
        # 设置x轴刻度和标签
        ax.set_xticks(x_positions)
        ax.set_xticklabels(datasets, fontsize=17, fontweight='bold')
        
        # 设置y轴标签
        ax.set_ylabel("构建时间 (千秒)", fontsize=19, fontweight='bold')
        ax.set_xlabel("数据集", fontsize=19, fontweight='bold')
        
        # 设置y轴刻度标签字体大小
        ax.tick_params(axis='y', labelsize=18)
        
        # 设置图表标题
        # ax.set_title(f"{idx_type} 索引构建时间比较", fontsize=20, fontweight='bold', pad=20)

        # 设置y轴范围
        if not idx_df.empty and 'Total Time (s)' in idx_df.columns:
            y_max = idx_df['Total Time (s)'].max() / 1000  # 转换为千秒
            ax.set_ylim(0, y_max * 1.2)
        else:
            ax.set_ylim(0, 1)
        
        # 添加图例，位置在右上角
        ax.legend(fontsize=15, loc='upper right', frameon=True, fancybox=True, shadow=True)
        
        # 移除网格线
        ax.grid(False)
        
        # 设置紧凑布局
        plt.tight_layout()
        
        # 保存图片为PNG和PDF格式
        base_filename = f"{idx_type.replace('-', '_').replace(' ', '_')}_索引构建时间比较"
        vector_formats = ['png', 'pdf']
        save_figure_multiple_formats(fig, base_filename, png_dir, vector_formats)
        
        # 使用Streamlit显示图表
        st.pyplot(fig)
        
        # 关闭图表以释放内存
        plt.close(fig)

def main():
    """
    主函数
    """
    # 设置Streamlit页面
    st.set_page_config(page_title="索引构建性能分析", page_icon="📊", layout="wide")
    st.title("索引构建性能分析")
    
    # 显示支持的矢量格式信息
    st.info("📄 图表将自动保存为多种格式：PNG（位图）、PDF、EPS、SVG、PS（矢量图），适用于学术论文和演示文稿")
    
    # 设置日志
    logger.info("开始运行索引性能分析")
    
    # 侧边栏控件
    with st.sidebar:
        st.header("参数设置")
        concurrent = st.selectbox("选择并发度", CONCURRENT_OPTIONS, index=0)
        show_data = st.checkbox("显示原始数据", value=True)
    
    # 读取结果文件
    results = find_result_files(concurrent)
    
    # 检查是否有数据
    has_data = False
    for dataset, arch_data in results.items():
        if any(df is not None and not df.empty for arch, df in arch_data.items()):
            has_data = True
            break
    
    if not has_data:
        st.warning("未找到任何数据，请检查数据文件是否存在")
        return
    
    # 合并结果并保存
    combined_results = save_combined_results(results)
    
    # 显示合并后的数据表
    if combined_results is not None:
        if show_data:
            st.subheader("数据概览")
            st.dataframe(combined_results)
            
        # 显示数据统计信息
        st.subheader("数据统计")
        arch_counts = combined_results['架构'].value_counts()
        st.text(f"架构分布: {dict(arch_counts)}")
        
        dataset_counts = combined_results['数据集'].value_counts()
        st.text(f"数据集分布: {dict(dataset_counts)}")
        
        index_counts = combined_results['Index Type'].value_counts()
        st.text(f"索引类型分布: {dict(index_counts)}")
        
        # 绘制索引构建时间图表
        plot_build_time(combined_results)
        
        # 记录日志
        logger.info("绘图完成")

def find_result_files(concurrent: int = 1) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    查找并读取结果文件
    
    Args:
        concurrent: 并发数
        
    Returns:
        包含所有架构和数据集数据的嵌套字典，格式为：{数据集: {架构: DataFrame}}
    """
    results = {}
    
    # 遍历所有架构文件夹
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for arch in ARCHITECTURES:
        arch_path = os.path.join(base_dir, arch)
        if not os.path.exists(arch_path):
            print(f"无法找到架构文件夹：{arch_path}")
            continue
        
        # 遍历所有数据集文件夹
        for dataset in DATASETS:
            dataset_path = os.path.join(arch_path, dataset, "index_build")
            if not os.path.exists(dataset_path):
                print(f"无法找到数据集文件夹：{dataset_path}")
                continue
            
            # 查找results开头的CSV文件
            result_files = glob.glob(os.path.join(dataset_path, "results_*.csv"))
            if not result_files:
                print(f"在 {dataset_path} 中未找到结果文件")
                continue
            
            # 逐个读取CSV文件
            for file_path in result_files:
                try:
                    df = pd.read_csv(file_path)
                    
                    # 确认必要的列存在
                    if 'concurrent' not in df.columns or 'time' not in df.columns or 'sql_file' not in df.columns:
                        st.warning(f"文件 {file_path} 缺少必要的列")
                        continue
                    
                    # 过滤并发数
                    df = df[df['concurrent'] == concurrent]
                    if df.empty:
                        continue
                    
                    # 添加索引类型列，从sql_file确定
                    df['index_type'] = df['sql_file'].apply(lambda x: 'HNSW' if 'hnsw' in x.lower() else 'IVF-Flat')
                    
                    # 将结果存储到嵌套字典中
                    if dataset not in results:
                        results[dataset] = {}
                    if arch not in results[dataset]:
                        results[dataset][arch] = df
                    else:
                        results[dataset][arch] = pd.concat([results[dataset][arch], df], ignore_index=True)
                    
                    logger.info(f"架构: {arch}, 数据集: {dataset}, 记录数: {len(df)}")
                    
                    # 记录日志但不在UI中显示过多信息
                    logger.info(f"已读取文件: {file_path}")
                except Exception as e:
                    st.error(f"读取文件 {file_path} 时出错: {e}")
    
    return results

def save_combined_results(results: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """
    合并所有结果并保存为CSV文件
    
    Args:
        results: 包含所有架构和数据集数据的嵌套字典
        
    Returns:
        合并后的DataFrame，相同架构、数据集、并发和索引类型的数据已计算平均值
    """
    # 准备合并的数据
    combined_data = []
    
    for dataset, arch_data in results.items():
        for arch, df in arch_data.items():
            if df is None or df.empty:
                continue
                
            # 为每行添加架构和数据集信息
            for _, row in df.iterrows():
                # 将架构名称映射为标准格式
                arch_label = ARCH_LABELS.get(arch, arch)
                combined_data.append({
                    '架构': arch_label,
                    '数据集': dataset,
                    'concurrent': row['concurrent'],
                    'time': row['time'],
                    'sql_file': row['sql_file'],
                    'Index Type': row['index_type']
                })
    
    # 创建合并后的DataFrame
    if not combined_data:
        print("没有数据可合并")
        return None
        
    combined_df = pd.DataFrame(combined_data)
    
    # 对相同架构、数据集、并发和索引类型的数据计算平均值
    st.text("正在对相同条件的多行数据计算平均值...")
    grouped_df = combined_df.groupby(['架构', '数据集', 'concurrent', 'Index Type']).agg({
        'time': 'mean',  # 计算时间平均值
        'sql_file': 'first'  # 保留第一个SQL文件名
    }).reset_index()
    
    # 显示分组统计信息
    group_info = []
    group_sizes = combined_df.groupby(['架构', '数据集', 'concurrent', 'Index Type']).size()
    for name, size in group_sizes.items():
        if size > 1:
            info = f"架构: {name[0]}, 数据集: {name[1]}, 并发: {name[2]}, 索引类型: {name[3]} - 合并了 {size} 条记录"
            group_info.append(info)
            st.text(info)
    
    # 保存为CSV文件并显示进度
    with st.spinner("正在保存合并后的数据..."):
        grouped_df.to_csv("combined_index_results.csv", index=False)
        time.sleep(0.5)  # 给用户一些视觉反馈
    
    st.success(f"已将合并数据保存为 combined_index_results.csv，共 {len(grouped_df)} 条记录 (原始记录: {len(combined_df)}条)")
    
    return grouped_df

if __name__ == "__main__":
    main()