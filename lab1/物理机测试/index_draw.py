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
import re

# 设置Matplotlib和Seaborn的中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 定义数据集和机器
DATASETS = ["SIFT1M", "GloVe1M", "NYTimes", "GIST1M"]
# 三台RISC-V机器，调整图例顺序
MACHINES = ["SG2042", "milkv", "SG2044"]
MACHINE_LABELS = {"SG2042": "SG2042", "SG2044": "SG2044", "milkv": "进迭时空"}
COLORS = {"SG2042": "blue", "SG2044": "orange", "milkv": "green"}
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
    """
    if plot_df.empty:
        st.warning(f"没有足够的数据来绘制{title}")
        return
    
    index_types = plot_df['Index Type'].unique()
    if len(index_types) == 1:
        title = f"{title} - {index_types[0]}"
    
    fig, ax = plt.subplots(figsize=fig_size)
    
    datasets = plot_df['Dataset'].unique()
    x_positions = np.arange(len(datasets))
    
    ordered_machines = MACHINES
    n_bars = len(ordered_machines) * len(index_types)
    width = 0.8 / n_bars  # 柱状图宽度
    
    legend_handles = []
    legend_labels = []
    
    bar_index = 0
    for idx_type in index_types:
        for machine in ordered_machines:
            mask = (plot_df['Architecture'] == machine) & (plot_df['Index Type'] == idx_type)
            if not any(mask):
                bar_index += 1
                continue
                
            data_subset = plot_df[mask]
            for j, dataset in enumerate(datasets):
                dataset_data = data_subset[data_subset['Dataset'] == dataset]
                if dataset_data.empty:
                    continue
                    
                bar_position = x_positions[j] + (bar_index - n_bars/2 + 0.5) * width
                y_value = dataset_data[y_column].iloc[0]
                color = COLORS.get(machine, "gray")
                
                ax.bar(bar_position, y_value, width, 
                       color=color, alpha=0.8)
                
                legend_key = f"{machine}-{idx_type}"
                if legend_key not in legend_labels:
                    legend_handles.append(plt.Rectangle((0,0), 1, 1, color=color, alpha=0.8))
                    legend_labels.append(legend_key)
            
            bar_index += 1
    
    ax.set_xticks(x_positions)
    ax.set_xticklabels(datasets, fontsize=15)
    ax.set_ylabel(y_label, fontsize=17)
    ax.set_xlabel(x_label, fontsize=17)
    ax.set_title(title, fontsize=20)

    # 获取当前y轴的范围
    y_min, y_max = ax.get_ylim()
    ax.set_ylim(0, y_max * 1.15)
    
    formatted_labels = [f"{label.split('-')[0]} ({label.split('-')[1]})" for label in legend_labels]
    ax.legend(legend_handles, formatted_labels, fontsize=12, loc='upper left', ncol=2)
    
    ax.grid(False)
    st.pyplot(fig)

def plot_build_time(df: pd.DataFrame):
    """
    绘制索引构建时间柱状图
    
    Args:
        df: 包含所有构建时间数据的DataFrame，至少包含'Architecture', 'Dataset', 'Index Type', 'time'列
    """
    st.subheader("索引构建时间比较")
    
    if df.empty:
        st.warning("没有足够的数据绘制图表")
        return
    
    plot_df = df.copy()
    
    if 'time' in plot_df.columns:
        plot_df.rename(columns={'time': 'Total Time (s)'}, inplace=True)
    elif 'execution_time' in plot_df.columns:
        plot_df.rename(columns={'execution_time': 'Total Time (s)'}, inplace=True)
    
    column_mapping = {
        '架构': 'Architecture',
        '数据集': 'Dataset',
        '索引类型': 'Index Type',
        '执行时间': 'Total Time (s)'
    }
    
    for old_col, new_col in column_mapping.items():
        if old_col in plot_df.columns:
            plot_df[new_col] = plot_df[old_col]
    
    required_cols = ['Architecture', 'Dataset', 'Index Type', 'Total Time (s)']
    if not all(col in plot_df.columns for col in required_cols):
        st.error(f"数据缺少必要的列: {required_cols}")
        return
    
    ordered_machines = MACHINES
    index_types = plot_df['Index Type'].unique()
    
    for idx_type in index_types:
        idx_df = plot_df[plot_df['Index Type'] == idx_type]
        if idx_df.empty:
            continue
        
        st.subheader(f"索引类型: {idx_type}")
        fig, ax = plt.subplots(figsize=(16, 10))
        
        datasets = idx_df['Dataset'].unique()
        x_positions = np.arange(len(datasets))
        
        n_bars = len(ordered_machines)
        width = 0.8 / n_bars
        
        legend_handles = []
        legend_labels = []
        
        for i, machine in enumerate(ordered_machines):
            data_subset = idx_df[idx_df['Architecture'] == machine]
            if data_subset.empty:
                continue
            
            for j, dataset in enumerate(datasets):
                dataset_data = data_subset[data_subset['Dataset'] == dataset]
                if dataset_data.empty:
                    continue
                    
                bar_position = x_positions[j] + (i - n_bars/2 + 0.5) * width
                y_value = dataset_data['Total Time (s)'].iloc[0]
                color = COLORS.get(machine, "gray")
                
                ax.bar(bar_position, y_value, width, color=color, alpha=0.8)
                
                if machine not in legend_labels:
                    legend_handles.append(plt.Rectangle((0,0), 1, 1, color=color, alpha=0.8))
                    legend_labels.append(machine)
        
        ax.set_xticks(x_positions)
        ax.set_xticklabels(datasets, fontsize=15)
        ax.set_ylabel("构建时间 (秒)", fontsize=17)
        ax.set_xlabel("数据集", fontsize=17)
        ax.set_title(f"{idx_type} 索引构建时间比较", fontsize=20)

        y_min, y_max = ax.get_ylim()
        ax.set_ylim(0, y_max * 1.15)
        
        ax.legend(legend_handles, legend_labels, fontsize=14, loc='upper left')
        ax.grid(False)
        plt.tight_layout()
        st.pyplot(fig)

def main():
    """
    主函数
    """
    st.set_page_config(page_title="PG索引分析", page_icon=":bar_chart:", layout="wide")
    st.title("pgvector索引构建性能分析")
    
    st.markdown("""
    <style>
    .reportview-container {
        background: #f0f2f6;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    ### 欢迎使用PostgreSQL索引性能分析工具
    该工具将帮助您比较不同 RISC-V 机器上的PostgreSQL索引性能。
    当前已配置的机器有：SG2042、SG2044和进迭时空。
    """)
    
    with st.spinner("正在加载数据..."):
        try:
            st.text("正在搜索索引构建结果文件...")
            
            result_df = find_result_files()
            
            if not result_df.empty:
                result_df = result_df[result_df['Dataset'] != 'DEEP1M']

                st.header("总体构建时间对比")
                
                st.subheader("数据过滤")
                concurrency_values = sorted(result_df['Concurrency'].unique())
                selected_concurrency = st.selectbox(
                    "选择并发级别", 
                    concurrency_values,
                    index=0 if len(concurrency_values) > 0 else None
                )
                
                if selected_concurrency is not None:
                    filtered_df = result_df[result_df['Concurrency'] == selected_concurrency]

                    if 'execution_time' in filtered_df.columns:
                        filtered_df['time'] = filtered_df['execution_time']
                    
                    column_mapping = {
                        'concurrent': 'Concurrency',
                        'sql_file': 'SQL File',
                        'dataset': 'Dataset', 
                        'index_type': 'Index Type'
                    }
                    
                    for old_col, new_col in column_mapping.items():
                        if old_col in filtered_df.columns and new_col not in filtered_df.columns:
                            filtered_df[new_col] = filtered_df[old_col]
                    
                    if 'Architecture' in filtered_df.columns and '架构' not in filtered_df.columns:
                        filtered_df['架构'] = filtered_df['Architecture']
                    if 'Dataset' in filtered_df.columns and '数据集' not in filtered_df.columns:
                        filtered_df['数据集'] = filtered_df['Dataset']
                    if 'Index Type' in filtered_df.columns and '索引类型' not in filtered_df.columns:
                        filtered_df['索引类型'] = filtered_df['Index Type']
                    
                    if 'execution_time' in filtered_df.columns and 'time' not in filtered_df.columns:
                        filtered_df['time'] = filtered_df['execution_time']
                    
                    plot_build_time(filtered_df)
                
    
            else:
                st.warning("没有找到索引构建结果文件。请确保三台机器目录(SG2042、SG2044、进迭时空)存在并包含results_*.csv文件。")
        
        except Exception as e:
            st.error(f"加载索引构建结果时出错: {str(e)}")
            logging.error(traceback.format_exc())

def find_result_files():
    """
    递归查找所有的结果文件，并将它们的数据加载到一个 DataFrame 中
    
    注意：
        - 机器名称是根据文件所在的目录确定的，而不是使用CSV文件中的arch列
        - CSV文件中的列名会被映射到标准化的列名
    
    返回：
        pandas.DataFrame: 包含所有结果数据的 DataFrame
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    logging.info(f"正在搜索目录: {base_dir}")
    
    machine_dirs = {
        "SG2042": os.path.join(base_dir, "SG2042"),
        "SG2044": os.path.join(base_dir, "SG2044"),
        "milkv": os.path.join(base_dir, "milkv")
    }
    
    all_results = []
    
    for machine_name, machine_dir in machine_dirs.items():
        if not os.path.exists(machine_dir):
            logging.warning(f"机器目录不存在: {machine_dir}")
            continue
            
        logging.info(f"正在搜索机器目录: {machine_dir}")
        
        for root, _, files in os.walk(machine_dir):
            for file in files:
                if file.startswith("results_") and file.endswith(".csv"):
                    file_path = os.path.join(root, file)
                    logging.info(f"处理文件: {file_path}")
                    try:
                        df = pd.read_csv(file_path)
                        
                        column_mapping = {
                            'concurrent': 'Concurrency',
                            'sql_file': 'SQL File',
                            'dataset': 'Dataset', 
                            'index_type': 'Index Type',
                            'execution_time': 'time',
                            '架构': 'Architecture',
                            '数据集': 'Dataset',
                            '索引类型': 'Index Type',
                            '执行时间': 'time'
                        }
                        
                        for old_col, new_col in column_mapping.items():
                            if old_col in df.columns:
                                df[new_col] = df[old_col]
                        
                        if 'Concurrency' not in df.columns:
                            concurrency_match = re.search(r'concurrency_([\d,]+)', file_path)
                            if concurrency_match:
                                concurrency = concurrency_match.group(1).split(',') 
                                df['Concurrency'] = concurrency[0]
                            else:
                                df['Concurrency'] = 1
                        
                        if 'SQL File' not in df.columns:
                            sql_match = re.search(r'sql_([\w]+)', file_path)
                            if sql_match:
                                df['SQL File'] = sql_match.group(1)
                            else:
                                df['SQL File'] = 'unknown'
                            
                        if 'Dataset' not in df.columns:
                            dataset_match = re.search(r'dataset_([\w]+)', file_path)
                            if dataset_match:
                                df['Dataset'] = dataset_match.group(1)
                            else:
                                parent_dir = os.path.basename(os.path.dirname(file_path))
                                dataset_dir_match = re.search(r'([\w]+)_\d+d', parent_dir)
                                if dataset_dir_match:
                                    df['Dataset'] = dataset_dir_match.group(1)
                                else:
                                    if any(x.isdigit() for x in parent_dir) and 'd' in parent_dir:
                                        match = re.search(r'([a-zA-Z]+)', parent_dir)
                                        if match:
                                            df['Dataset'] = match.group(1)
                                        else:
                                            df['Dataset'] = parent_dir
                                    else:
                                        df['Dataset'] = parent_dir
                        
                        df['Architecture'] = machine_name
                        
                        if 'Index Type' not in df.columns:
                            if 'SQL File' in df.columns:
                                df['Index Type'] = df['SQL File'].apply(
                                    lambda x: 'HNSW' if 'hnsw' in str(x).lower() else 'IVF-Flat'
                                )
                            elif 'sql_file' in df.columns:
                                df['Index Type'] = df['sql_file'].apply(
                                    lambda x: 'HNSW' if 'hnsw' in str(x).lower() else 'IVF-Flat'
                                )
                        
                        all_results.append(df)
                        logging.info(f"成功加载文件: {file_path}")
                    except Exception as e:
                        logging.error(f"处理文件 {file_path} 时出错: {str(e)}")
                        import traceback
                        logging.error(traceback.format_exc())
    
    if not all_results:
        logging.warning("没有找到任何结果文件")
        return pd.DataFrame()
    
    try:
        combined_results = pd.concat(all_results, ignore_index=True)
        logging.info(f"成功合并 {len(all_results)} 个结果文件")
        
        for col in combined_results.columns:
            if col in ['Concurrency']:
                combined_results[col] = pd.to_numeric(combined_results[col], errors='coerce')
        
        if 'type' in combined_results.columns:
            group_cols = ['Architecture', 'Dataset', 'Index Type', 'Concurrency', 'SQL File']
            group_cols = [col for col in group_cols if col in combined_results.columns]
            
            none_type_df = combined_results[combined_results['type'] == 'none'].copy()
            
            if not none_type_df.empty:
                time_col = 'execution_time' if 'execution_time' in none_type_df.columns else 'time'
                if time_col in none_type_df.columns:
                    avg_time = none_type_df.groupby(group_cols)[time_col].mean().reset_index()
                    avg_time.rename(columns={time_col: 'time'}, inplace=True)
                    
                    if 'time' in combined_results.columns:
                        combined_results.drop('time', axis=1, inplace=True)
                    if 'execution_time' in combined_results.columns:
                        combined_results.drop('execution_time', axis=1, inplace=True)
                    
                    combined_results = pd.merge(combined_results.drop_duplicates(subset=group_cols), 
                                                avg_time, on=group_cols, how='left')
        
        logging.info(f"发现的机器: {combined_results['Architecture'].unique()}")
        logging.info(f"发现的数据集: {combined_results['Dataset'].unique()}")
        
        return combined_results
    except Exception as e:
        logging.error(f"合并结果时出错: {str(e)}")
        return pd.DataFrame()

if __name__ == "__main__":
    main()
