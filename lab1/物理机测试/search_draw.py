import os
import glob
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import streamlit as st
import time
import logging
from typing import Dict, List, Tuple, Optional
import ast
from matplotlib.ticker import MaxNLocator

# 配置matplotlib
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 设置中文字体
plt.rcParams["axes.unicode_minus"] = False  # 正确显示负号

# 配置日志记录
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 定义三台RISC-V机器（按图例顺序）
MACHINES = ["SG2042", "milkv", "SG2044"]

# 为每台机器定义颜色
COLORS = {
    "SG2042": "blue",
    "SG2044": "orange",
    "milkv": "green",
}

# 为每台机器定义标签
MACHINE_LABELS = {
    "SG2042": "SG2042",
    "SG2044": "SG2044",
    "milkv": "milkv",
}

# 固定数据集顺序用于横坐标（统一为简写名称）
DATASETS = ["SIFT1M", "GloVe1M", "NYTimes", "GIST1M"]
DATASET_MAP = {
    "sift1m": "SIFT1M",
    "sift": "SIFT1M",
    "sift128euclidean": "SIFT1M",
    "sift128": "SIFT1M",
    "glove1m": "GloVe1M",
    "glove": "GloVe1M",
    "glove200angular": "GloVe1M",
    "nytimes": "NYTimes",
    "nytimes256angular": "NYTimes",
    "gist1m": "GIST1M",
    "gist": "GIST1M",
    "gist960euclidean": "GIST1M",
    "deep1m": "DEEP1M",
    "deepimage96angular": "DEEP1M",
    "deep": "DEEP1M",
    "deepimage": "DEEP1M",
}

# 定义测试类型
TEST_TYPES = ["throughput", "latency"]
TEST_TYPE_LABELS = {
    "throughput": "吞吐量(QPS)",
    "latency": "平均延迟(毫秒)"
}

# 搜索测试相关列名映射
COLUMN_MAPPING = {
    "throughput(qps)": "throughput",
    "avg_time_per_query(ms)": "latency"
}


def normalize_dataset(name: str) -> str:
    """将数据集名称标准化为统一格式"""
    if not isinstance(name, str):
        return name
    key = re.sub(r'[^a-zA-Z0-9]', '', name).lower()
    return DATASET_MAP.get(key, name)


def plot_grouped_bar(plot_df: pd.DataFrame, 
                    x_label: str,
                    y_label: str, 
                    title: str, 
                    y_column: str,
                    fig_size: Tuple[int, int] = (14, 8)):
    """
    绘制分组柱状图的通用函数
    """
    if plot_df.empty:
        st.warning(f"没有数据可供绘制 {title} 图表")
        return

    plot_df = plot_df.copy()
    if 'Dataset' in plot_df.columns:
        plot_df['Dataset'] = plot_df['Dataset'].apply(normalize_dataset)
    
    index_types = plot_df['Index Type'].unique()
    if len(index_types) == 1:
        title = f"{title} - {index_types[0]}"
        
    fig, ax = plt.subplots(figsize=fig_size)
    
    available_datasets = plot_df['Dataset'].unique().tolist()
    datasets = [ds for ds in DATASETS if ds in available_datasets]
    if not datasets:
        datasets = available_datasets
    x_positions = np.arange(len(datasets))
    
    ordered_machines = MACHINES
    n_bars = len(ordered_machines) * len(index_types)
    width = 0.8 / n_bars
    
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
                
                legend_key = machine
                if legend_key not in legend_labels:
                    legend_handles.append(plt.Rectangle((0,0), 1, 1, color=color, alpha=0.8))
                    legend_labels.append(legend_key)
            
            bar_index += 1
    
    ax.set_xticks(x_positions)
    ax.set_xticklabels(datasets, fontsize=15)
    ax.set_ylabel(y_label, fontsize=17)
    ax.set_xlabel(x_label, fontsize=17)
    ax.set_title(title, fontsize=20)
    
    _, y_max = ax.get_ylim()
    ax.set_ylim(0, y_max * 1.15)
    
    formatted_labels = [MACHINE_LABELS.get(label, label) for label in legend_labels]
    ax.legend(legend_handles, formatted_labels, fontsize=12, loc='upper left', ncol=1)
    ax.grid(False)
    st.pyplot(fig)


def plot_performance_comparison(df: pd.DataFrame, test_type: str):
    """
    绘制不同机器的性能对比图
    """
    if df.empty:
        st.warning(f"没有 {test_type} 数据可供绘制")
        return
        
    plot_df = df.copy()
    y_column = test_type
    title = f"{TEST_TYPE_LABELS.get(test_type, test_type)} 比较"
    x_label = "数据集"
    y_label = TEST_TYPE_LABELS.get(test_type, test_type)
    
    plot_grouped_bar(plot_df, x_label, y_label, title, y_column)


def plot_concurrency_impact(df: pd.DataFrame, index_type: str, dataset: str):
    """
    使用柱状图绘制并发度对性能的影响
    """
    filtered_df = df.copy()
    if 'Dataset' in filtered_df.columns:
        filtered_df['Dataset'] = filtered_df['Dataset'].apply(normalize_dataset)
    filtered_df = filtered_df[(filtered_df['Index Type'] == index_type) & (filtered_df['Dataset'] == dataset)]
    
    if filtered_df.empty:
        st.warning(f"没有 {index_type} 索引在 {dataset} 数据集上的并发性能数据")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    metrics = ["throughput", "latency"]
    titles = ["吞吐量(QPS)", "平均延迟(毫秒)"]
    
    for i, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[i]
        
        concurrency_values = sorted(filtered_df['Concurrency'].unique())
        x_pos = np.arange(len(concurrency_values))
        
        ordered_machines = MACHINES
        n_bars = len(ordered_machines)
        width = 0.8 / n_bars
        
        for j, machine in enumerate(ordered_machines):
            machine_data = filtered_df[filtered_df['Architecture'] == machine]
            if machine_data.empty:
                continue
            
            values = []
            for conc in concurrency_values:
                conc_data = machine_data[machine_data['Concurrency'] == conc]
                value = conc_data[metric].iloc[0] if not conc_data.empty else 0
                values.append(value)
            
            bar_positions = x_pos + (j - n_bars/2 + 0.5) * width
            color = COLORS.get(machine, "gray")
            
            ax.bar(
                bar_positions, 
                values, 
                width, 
                color=color, 
                alpha=0.8,
                label=MACHINE_LABELS.get(machine, machine)
            )
        
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(c) for c in concurrency_values], fontsize=15)
        ax.set_xlabel('并发度', fontsize=17)
        ax.set_ylabel(title, fontsize=17)
        ax.set_title(title, fontsize=20)

        _, y_max = ax.get_ylim()
        ax.set_ylim(0, y_max * 1.15)

        ax.legend(fontsize=12, loc='upper left', ncol=1)
        ax.grid(False)
    
    plt.suptitle(f"{index_type} 索引在 {dataset} 数据集上的并发性能", fontsize=20)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    st.pyplot(fig)


def find_result_files():
    """
    递归查找所有的搜索测试结果文件，并将它们的数据加载到一个 DataFrame 中
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    logging.info(f"正在搜索目录: {base_dir}")
    
    result_dirs = []
    for machine in MACHINES:
        pattern = f"search/search_results_{machine}_*"
        machine_dirs = [d for d in glob.glob(os.path.join(base_dir, pattern)) if os.path.isdir(d)]
        result_dirs.extend(machine_dirs)
    
    logging.info(f"找到 {len(result_dirs)} 个结果目录: {result_dirs}")
    
    all_results = []
    
    for result_dir in result_dirs:
        dir_name = os.path.basename(result_dir)
        machine_match = re.search(r'search_results_([^_]+)_', dir_name)
        if not machine_match:
            logging.warning(f"无法从目录名 {dir_name} 中提取机器名")
            continue
            
        machine_name = machine_match.group(1)
        if machine_name not in MACHINES:
            logging.warning(f"目录名中的机器名 {machine_name} 不在已定义的机器列表中")
            continue
            
        logging.info(f"处理机器 {machine_name} 的结果目录: {result_dir}")
        
        normal_dirs = glob.glob(os.path.join(result_dir, "normal_*"))
        
        if normal_dirs:
            logging.info(f"在 {result_dir} 中找到 {len(normal_dirs)} 个normal子目录")
            for normal_dir in normal_dirs:
                dir_basename = os.path.basename(normal_dir)
                parts = dir_basename.split('_')
                if len(parts) >= 3:
                    dataset = parts[1]
                    index_type = parts[2]
                    logging.info(f"从目录名提取的数据集: {dataset}, 索引类型: {index_type}")
                else:
                    logging.warning(f"无法从目录名 {dir_basename} 提取数据集和索引类型")
                    dataset = None
                    index_type = None
                
                normal_csv_files = glob.glob(os.path.join(normal_dir, "*.csv"))
                for csv_file in normal_csv_files:
                    logging.info(f"处理CSV文件: {csv_file}")
                    try:
                        df = pd.read_csv(csv_file)
                        
                        if df.empty or not all(col in df.columns for col in COLUMN_MAPPING.keys()):
                            logging.warning(f"CSV文件 {csv_file} 为空或缺少必要列")
                            continue
                        
                        df['Architecture'] = machine_name
                        
                        if 'concurrency' in df.columns:
                            df.rename(columns={'concurrency': 'Concurrency'}, inplace=True)
                        
                        if 'dataset' in df.columns:
                            df.rename(columns={'dataset': 'Dataset'}, inplace=True)
                        elif dataset:
                            df['Dataset'] = dataset
                        
                        if 'index_type' in df.columns:
                            df.rename(columns={'index_type': 'Index Type'}, inplace=True)
                        elif index_type:
                            df['Index Type'] = index_type
                        
                        for original, standard in COLUMN_MAPPING.items():
                            if original in df.columns:
                                df[standard] = df[original]
                        
                        if 'Dataset' in df.columns:
                            df['Dataset'] = df['Dataset'].apply(normalize_dataset)
                        
                        all_results.append(df)
                        logging.info(f"成功加载 {len(df)} 行数据")
                        
                    except Exception as e:
                        logging.error(f"处理文件 {csv_file} 时出错: {str(e)}")
                        import traceback
                        logging.error(traceback.format_exc())
                        
        csv_files = glob.glob(os.path.join(result_dir, "*.csv"))
        if csv_files:
            logging.info(f"在顶层目录 {result_dir} 中找到 {len(csv_files)} 个CSV文件")
            for csv_file in csv_files:
                logging.info(f"处理CSV文件: {csv_file}")
                try:
                    df = pd.read_csv(csv_file)
                    
                    if df.empty or not all(col in df.columns for col in COLUMN_MAPPING.keys()):
                        logging.warning(f"CSV文件 {csv_file} 为空或缺少必要列")
                        continue
                    
                    df['Architecture'] = machine_name
                    
                    if 'concurrency' in df.columns:
                        df.rename(columns={'concurrency': 'Concurrency'}, inplace=True)
                    
                    if 'dataset' in df.columns:
                        df.rename(columns={'dataset': 'Dataset'}, inplace=True)
                    
                    if 'index_type' in df.columns:
                        df.rename(columns={'index_type': 'Index Type'}, inplace=True)
                    
                    for original, standard in COLUMN_MAPPING.items():
                        if original in df.columns:
                            df[standard] = df[original]
                    
                    if 'Dataset' in df.columns:
                        df['Dataset'] = df['Dataset'].apply(normalize_dataset)
                    
                    all_results.append(df)
                    logging.info(f"成功加载 {len(df)} 行数据")
                    
                except Exception as e:
                    logging.error(f"处理文件 {csv_file} 时出错: {str(e)}")
                    import traceback
                    logging.error(traceback.format_exc())
    
    if not all_results:
        logging.warning("没有找到任何结果文件")
        return pd.DataFrame()
    
    try:
        combined_results = pd.concat(all_results, ignore_index=True)
        logging.info(f"成功合并 {len(all_results)} 个结果文件，共 {len(combined_results)} 行数据")
        
        logging.info(f"发现的机器: {combined_results['Architecture'].unique()}")
        logging.info(f"发现的数据集: {combined_results['Dataset'].unique()}")
        logging.info(f"发现的索引类型: {combined_results['Index Type'].unique()}")
        
        return combined_results
    except Exception as e:
        logging.error(f"合并结果时出错: {str(e)}")
        return pd.DataFrame()


def main():
    """
    主函数
    """
    st.set_page_config(page_title="PG向量搜索分析", page_icon=":bar_chart:", layout="wide")
    st.title("PostgreSQL向量搜索性能分析")
    
    st.markdown("""
    <style>
    .reportview-container {
        background: #f0f2f6;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    ### 欢迎使用PostgreSQL向量搜索性能分析工具
    该工具将帮助您比较不同 RISC-V 机器上的PostgreSQL向量搜索性能。
    当前已配置的机器有：SG2042、SG2044和进迭时空。
    """)
    
    with st.spinner("正在加载数据..."):
        try:
            st.text("正在搜索测试结果文件...")
            
            result_df = find_result_files()
            
            if not result_df.empty:
                result_df['Dataset'] = result_df['Dataset'].apply(normalize_dataset)
                result_df = result_df[result_df['Dataset'] != 'DEEP1M']

                st.header("搜索性能总体对比")
                
                st.subheader("发现的数据")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.write("机器:")
                    for machine in result_df['Architecture'].unique():
                        st.write(f"- {machine}")
                with col2:
                    st.write("数据集:")
                    for dataset in result_df['Dataset'].unique():
                        st.write(f"- {dataset}")
                with col3:
                    st.write("索引类型:")
                    for idx_type in result_df['Index Type'].unique():
                        st.write(f"- {idx_type}")
                
                st.subheader("数据筛选")
                
                concurrency_values = sorted(result_df['Concurrency'].unique())
                selected_concurrency = st.selectbox(
                    "选择并发级别", 
                    concurrency_values,
                    index=0 if len(concurrency_values) > 0 else None
                )
                
                index_types = result_df['Index Type'].unique()
                selected_index_type = st.selectbox(
                    "选择索引类型",
                    index_types,
                    index=0 if len(index_types) > 0 else None
                )
                
                if selected_concurrency is not None and selected_index_type is not None:
                    filtered_df = result_df[
                        (result_df['Concurrency'] == selected_concurrency) & 
                        (result_df['Index Type'] == selected_index_type)
                    ]
                    st.text(f"已选择 {len(filtered_df)} 行数据，并发级别 = {selected_concurrency}，索引类型 = {selected_index_type}")
                    
                    st.subheader("性能指标对比")
                    
                    st.markdown("#### 吞吐量对比 (QPS)")
                    plot_performance_comparison(filtered_df, "throughput")
                    
                    st.markdown("#### 延迟对比 (毫秒)")
                    plot_performance_comparison(filtered_df, "latency")
                
                st.subheader("并发度影响分析")
                
                available_datasets = result_df['Dataset'].apply(normalize_dataset).unique().tolist()
                datasets = [ds for ds in DATASETS if ds in available_datasets]
                if not datasets:
                    datasets = available_datasets
                selected_dataset = st.selectbox(
                    "选择数据集",
                    datasets,
                    index=0 if len(datasets) > 0 else None
                )
                
                if selected_dataset is not None and selected_index_type is not None:
                    plot_concurrency_impact(result_df, selected_index_type, selected_dataset)
                
                with st.expander("显示原始数据"):
                    st.dataframe(result_df)
            else:
                st.warning("没有找到任何测试结果文件。请确保您已运行search_test.py生成数据。")
                st.info("搜索结果文件应保存在以'search_results_机器名_时间戳'命名的目录中。")
        
        except Exception as e:
            st.error(f"加载测试结果时出错: {str(e)}")
            logging.error(traceback.format_exc())


if __name__ == "__main__":
    main()
