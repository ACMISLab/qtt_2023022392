import os
import sys
import time
import csv
import subprocess
import threading
from collections import defaultdict
import numpy as np
import pandas as pd
from datetime import datetime
import pytz
import re
import logging
import json
import argparse

# 导入SQL模板
from sql_templates import (
    INIT_SQL_TEMPLATE, 
    HNSW_INDEX_CREATE_TEMPLATE, 
    IVFFLAT_INDEX_CREATE_TEMPLATE,
    HNSW_EF_CONSTRUCTION,
    DATASET_TABLE_MAPPING,
    DATASET_CLUSTERS_MAPPING
)

################ Global Variables ##################
shanghai_tz = pytz.timezone("Asia/Shanghai")
basic_path = os.getcwd()
MAX_MPSTAT_FILE_SIZE = 100 * 1024 * 1024  # 100MB，可以根据需要调整
MAX_SMEM_FILE_SIZE = 100 * 1024 * 1024  # 100MB，可以根据需要调整
MAX_VMSTAT_FILE_SIZE = 100 * 1024 * 1024  # 100MB，可以根据需要调整
# 默认值，会被命令行参数覆盖
CGROUP_NAME = "pg_limits"
PG_USER = "qtt"
PG_PORT = "5433"
pg_dir = "/home/qtt/worksapces/pg/pgBuild_ch3/"
PG_DB = "lab3"
global_index_type = "hnsw"  # 默认索引类型
# 新增：是否支持perf stat -G参数，默认为True
SUPPORT_PERF_STAT_G = True


# 获取cgroup中当前所有进程的PID列表
def get_cgroup_pids(cgroup_name_param=None):
    """获取指定cgroup中的所有进程PID"""
    global CGROUP_NAME
    
    if cgroup_name_param is None:
        cgroup_name_param = CGROUP_NAME
        
    cgroup_path = "/sys/fs/cgroup"
    procs_file = f"{cgroup_path}/{cgroup_name_param}/cgroup.procs"
    
    try:
        if os.path.exists(procs_file):
            with open(procs_file, 'r') as f:
                pids = [line.strip() for line in f.readlines() if line.strip()]
                # 过滤掉无效的PID
                valid_pids = []
                for pid in pids:
                    try:
                        int(pid)  # 验证是否为有效的数字
                        valid_pids.append(pid)
                    except ValueError:
                        continue
                logging.info(f"从{procs_file}读取到{len(valid_pids)}个进程PID: {valid_pids}")
                return valid_pids
        else:
            logging.warning(f"cgroup.procs文件不存在: {procs_file}")
    except Exception as e:
        logging.error(f"读取cgroup.procs文件时出错: {e}")
    
    return []


def check_perf_stat_g_support():
    """检测系统是否支持perf stat -G参数"""
    try:
        # 运行perf stat --help并检查输出中是否包含-G选项
        result = subprocess.run(['perf', 'stat', '--help'], 
                              capture_output=True, text=True, timeout=10)
        help_text = result.stdout + result.stderr
        
        # 检查是否有-G或--cgroup选项
        supports_g = '-G' in help_text or '--cgroup' in help_text
        
        if supports_g:
            logging.info("系统支持perf stat -G/--cgroup参数")
        else:
            logging.info("系统不支持perf stat -G/--cgroup参数，将使用进程PID监控")
            
        return supports_g
    except Exception as e:
        logging.error(f"检测perf stat -G支持时出错: {e}")
        return False


def build_perf_stat_command(events_str, output_file, cgroup_name_param=None, support_g=None):
    """构建perf stat命令，根据系统支持情况选择不同的参数（向后兼容版本）"""
    cmd, _ = build_adaptive_perf_stat_command(events_str, output_file, cgroup_name_param, support_g)
    return cmd


def build_adaptive_perf_stat_command(events_str, output_file, cgroup_name_param=None, support_g=None):
    """
    构建自适应的perf stat命令，支持动态PID监控
    
    返回：
        (command, use_pid_mode): 命令列表和是否使用PID模式的标志
    """
    global SUPPORT_PERF_STAT_G, CGROUP_NAME
    
    if cgroup_name_param is None:
        cgroup_name_param = CGROUP_NAME
    if support_g is None:
        support_g = SUPPORT_PERF_STAT_G
    
    base_cmd = ["sudo", "perf", "stat", "-a", "-e", events_str, "-o", output_file]
    
    if support_g:
        # 如果支持-G参数，使用cgroup监控（最佳方案）
        cmd = base_cmd + ["--cgroup", cgroup_name_param]
        logging.info(f"使用cgroup监控模式: --cgroup {cgroup_name_param}")
        return cmd, False
    else:
        # 如果不支持-G参数，使用进程PID监控（需要动态更新）
        pids = get_cgroup_pids(cgroup_name_param)
        if pids:
            pid_list = ",".join(pids)
            cmd = base_cmd + ["-p", pid_list]
            logging.info(f"使用进程PID监控模式: -p {pid_list}")
            return cmd, True
        else:
            # 如果没有找到进程，回退到基本监控模式
            cmd = base_cmd
            logging.warning("未找到cgroup中的进程，使用全局监控模式")
            return cmd, False


def monitor_cgroup_pids(cgroup_name_param=None, check_interval=1.0):
    """动态监控cgroup中的进程变化，返回最新的PID列表"""
    if cgroup_name_param is None:
        cgroup_name_param = CGROUP_NAME
    
    initial_pids = set(get_cgroup_pids(cgroup_name_param))
    current_pids = initial_pids.copy()
    
    logging.info(f"开始监控cgroup {cgroup_name_param} 中的进程变化")
    logging.info(f"初始进程PID: {sorted(initial_pids)}")
    
    while True:
        time.sleep(check_interval)
        new_pids = set(get_cgroup_pids(cgroup_name_param))
        
        if new_pids != current_pids:
            added_pids = new_pids - current_pids
            removed_pids = current_pids - new_pids
            
            if added_pids:
                logging.info(f"新增进程PID: {sorted(added_pids)}")
            if removed_pids:
                logging.info(f"移除进程PID: {sorted(removed_pids)}")
            
            current_pids = new_pids
            logging.info(f"当前活跃进程PID: {sorted(current_pids)}")
        
        yield sorted(current_pids)


class DynamicPerfStatMonitor:
    """动态perf stat监控器，支持进程PID变化时自动重启perf stat"""
    
    def __init__(self, events_str, output_file, cgroup_name_param, support_g):
        self.events_str = events_str
        self.output_file = output_file
        self.cgroup_name_param = cgroup_name_param
        self.support_g = support_g
        self.perf_processes = []
        self.monitoring_thread = None
        self.stop_event = threading.Event()
        self.current_pids = set()
        self.output_counter = 0
        
        # 新增：预启动监控池
        self.pre_started_processes = []  # 预启动的perf进程池
        self.max_pre_start = 3  # 最多预启动3个进程
        self.pending_pids = []  # 等待监控的PID队列
    
    def start_monitoring(self):
        """开始动态监控"""
        # 构建初始命令
        cmd, use_pid_mode = build_adaptive_perf_stat_command(
            self.events_str, self._get_output_file(), 
            self.cgroup_name_param, self.support_g
        )
        
        if not use_pid_mode:
            # 如果不使用PID模式（即支持-G参数），直接启动一个perf stat进程
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.perf_processes.append(proc)
            logging.info(f"启动静态perf stat监控，PID: {proc.pid}")
            return proc
        else:
            # 如果使用PID模式，启动动态监控
            logging.info("初始化动态PID监控模式")
            
            # 先启动预启动池
            self._prepare_pre_started_pool()
            
            # 先启动监控线程，再检查进程
            self.monitoring_thread = threading.Thread(target=self._monitor_pid_changes)
            self.monitoring_thread.daemon = True
            self.monitoring_thread.start()
            logging.info("动态监控线程已启动")
            
            # 获取当前PID并启动初始监控
            self.current_pids = set(get_cgroup_pids(self.cgroup_name_param))
            
            # 启动初始的perf stat进程
            if self.current_pids:
                initial_proc = self._start_perf_for_pids(self.current_pids)
                if initial_proc:
                    self.perf_processes.append(initial_proc)
                    logging.info(f"为初始进程启动perf stat监控，PID: {initial_proc.pid}")
            else:
                logging.warning("未找到初始进程，将等待新进程出现")
            
            return self.perf_processes[0] if self.perf_processes else None
    
    def _get_output_file(self):
        """获取输出文件名（支持多个输出文件）"""
        if self.output_counter == 0:
            return self.output_file
        else:
            base, ext = os.path.splitext(self.output_file)
            return f"{base}_{self.output_counter}{ext}"
    
    def _start_perf_for_pids(self, pids):
        """为指定的PID列表启动perf stat"""
        if not pids:
            return None
            
        pid_list = ",".join(str(pid) for pid in sorted(pids))
        cmd = ["sudo", "perf", "stat", "-a", "-e", self.events_str, 
               "-o", self._get_output_file(), "-p", pid_list]
        
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            logging.info(f"为PID {pid_list} 启动perf stat监控，进程PID: {proc.pid}")
            self.output_counter += 1
            return proc
        except Exception as e:
            logging.error(f"启动perf stat失败: {e}")
            return None
    
    def _monitor_pid_changes(self):
        """监控PID变化并动态调整perf stat进程"""
        logging.info("开始动态PID监控线程")
        last_check_time = time.time()
        
        while not self.stop_event.is_set():
            try:
                time.sleep(0.2)  # 减少检查间隔到0.2秒，更快响应
                
                # 每0.5秒检查一次PID变化（更频繁的检查）
                current_time = time.time()
                if current_time - last_check_time < 0.5:
                    continue
                last_check_time = current_time
                
                new_pids = set(get_cgroup_pids(self.cgroup_name_param))
                
                if new_pids != self.current_pids:
                    added_pids = new_pids - self.current_pids
                    removed_pids = self.current_pids - new_pids
                    
                    if added_pids:
                        logging.info(f"检测到新进程: {sorted(added_pids)}")
                        # 使用快速监控机制
                        new_proc = self._quickly_monitor_new_pids(added_pids)
                        if new_proc:
                            logging.info(f"已快速启动新进程监控")
                        else:
                            logging.warning(f"快速监控新进程失败")
                    
                    if removed_pids:
                        logging.info(f"检测到进程退出: {sorted(removed_pids)}")
                        # 注意：已经启动的perf进程会继续运行直到停止
                    
                    self.current_pids = new_pids
                    
            except Exception as e:
                logging.error(f"PID监控线程出错: {e}")
        
        logging.info("PID监控线程结束")
    
    def stop_monitoring(self):
        """停止所有监控"""
        logging.info("停止动态perf stat监控")
        
        # 停止监控线程
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            self.stop_event.set()
            self.monitoring_thread.join(timeout=5)
        
        # 停止所有perf进程
        for i, proc in enumerate(self.perf_processes):
            if proc and proc.poll() is None:
                try:
                    logging.info(f"停止perf stat进程 {i+1}/{len(self.perf_processes)} (PID: {proc.pid})")
                    terminate_perf_process(proc.pid, 'stat')
                except Exception as e:
                    logging.error(f"停止perf进程时出错: {e}")
        
        # 清理预启动进程池
        for proc_info in self.pre_started_processes:
            try:
                proc = proc_info['process']
                if proc and proc.poll() is None:
                    proc.terminate()
                    logging.info(f"清理预启动进程: PID {proc.pid}")
            except Exception as e:
                logging.error(f"清理预启动进程时出错: {e}")
                
        if self.output_counter <= 1:
            return  # 只有一个文件，无需合并
        
        try:
            logging.info(f"合并 {self.output_counter} 个perf stat输出文件")
            
            # 收集所有输出文件
            output_files = []
            base, ext = os.path.splitext(self.output_file)
            
            # 检查主文件（output_counter=0时的文件）
            if os.path.exists(self.output_file):
                output_files.append(self.output_file)
            
            # 检查所有编号文件（从1到output_counter）
            for i in range(1, self.output_counter + 1):
                numbered_file = f"{base}_{i}{ext}"
                if os.path.exists(numbered_file):
                    output_files.append(numbered_file)
            
            # 创建合并后的文件
            merged_file = self.output_file + ".merged"
            
            with open(merged_file, 'w') as merged:
                merged.write("# 合并的perf stat输出文件\n")
                merged.write(f"# 包含 {len(output_files)} 个文件的数据\n\n")
                
                for i, file_path in enumerate(output_files):
                    if os.path.exists(file_path):
                        merged.write(f"# === 文件 {i+1}: {os.path.basename(file_path)} ===\n")
                        with open(file_path, 'r') as f:
                            merged.write(f.read())
                        merged.write(f"\n# === 文件 {i+1} 结束 ===\n\n")
            
            logging.info(f"已合并输出到: {merged_file}")
            
        except Exception as e:
            logging.error(f"合并输出文件时出错: {e}")
    
    def _prepare_pre_started_pool(self):
        """预启动一些perf stat进程，以便快速响应新进程"""
        logging.info(f"预启动 {self.max_pre_start} 个perf stat进程池")
        
        for i in range(self.max_pre_start):
            # 创建一个占位进程（监控系统进程1，基本无负载）
            placeholder_cmd = ["sudo", "perf", "stat", "-a", "-e", self.events_str, 
                             "-o", f"/tmp/perf_placeholder_{i}_{os.getpid()}.txt", "-p", "1"]
            
            try:
                proc = subprocess.Popen(placeholder_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                self.pre_started_processes.append({
                    'process': proc,
                    'index': i,
                    'in_use': False,
                    'placeholder_file': f"/tmp/perf_placeholder_{i}_{os.getpid()}.txt"
                })
                logging.info(f"预启动perf进程 {i}: PID {proc.pid}")
                time.sleep(0.1)  # 短暂间隔避免同时启动过多进程
            except Exception as e:
                logging.error(f"预启动perf进程 {i} 失败: {e}")
        
        logging.info(f"成功预启动 {len(self.pre_started_processes)} 个perf进程")
    
    def _get_available_pre_started_process(self):
        """获取一个可用的预启动进程"""
        for proc_info in self.pre_started_processes:
            if not proc_info['in_use'] and proc_info['process'].poll() is None:
                proc_info['in_use'] = True
                return proc_info
        return None
    
    def _quickly_monitor_new_pids(self, new_pids):
        """快速监控新进程，优先使用预启动的进程"""
        if not new_pids:
            return
        
        logging.info(f"快速监控新进程: {sorted(new_pids)}")
        
        # 先验证这些PID是否仍然存在
        valid_pids = []
        for pid in new_pids:
            try:
                # 检查进程是否存在
                result = subprocess.run(['ps', '-p', str(pid)], 
                                      capture_output=True, text=True, check=False)
                if result.returncode == 0:
                    valid_pids.append(pid)
                else:
                    logging.warning(f"进程 {pid} 已经不存在，跳过监控")
            except Exception as e:
                logging.warning(f"检查进程 {pid} 时出错: {e}")
        
        if not valid_pids:
            logging.warning("所有新进程都已退出，无法启动监控")
            return None
        
        # 尝试使用预启动的进程
        available_proc = self._get_available_pre_started_process()
        if available_proc:
            try:
                # 停止占位进程
                old_proc = available_proc['process']
                if old_proc.poll() is None:
                    old_proc.terminate()
                    time.sleep(0.05)  # 减少等待时间以提高响应速度
                
                # 立即启动新的监控
                pid_list = ",".join(str(pid) for pid in sorted(valid_pids))
                new_cmd = ["sudo", "perf", "stat", "-a", "-e", self.events_str, 
                          "-o", self._get_output_file(), "-p", pid_list]
                
                new_proc = subprocess.Popen(new_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                available_proc['process'] = new_proc
                
                self.perf_processes.append(new_proc)
                self.output_counter += 1
                
                logging.info(f"快速启动监控 PID {sorted(valid_pids)}，perf进程: {new_proc.pid}")
                
                # 清理占位文件
                try:
                    placeholder_file = available_proc['placeholder_file']
                    if os.path.exists(placeholder_file):
                        os.remove(placeholder_file)
                except:
                    pass
                
                # 重新补充预启动池
                self._replenish_pre_started_pool()
                
                return new_proc
            except Exception as e:
                logging.error(f"快速监控失败，回退到常规方式: {e}")
                available_proc['in_use'] = False
        
        # 回退到常规方式
        if valid_pids:
            return self._start_perf_for_pids(valid_pids)
        return None

    def _replenish_pre_started_pool(self):
        """补充预启动进程池"""
        try:
            # 检查当前可用的预启动进程数量
            available_count = sum(1 for proc_info in self.pre_started_processes 
                                if not proc_info['in_use'] and proc_info['process'].poll() is None)
            
            need_count = self.max_pre_start - available_count
            if need_count <= 0:
                return
            
            logging.info(f"补充预启动池，需要添加 {need_count} 个进程")
            
            for i in range(need_count):
                # 找到可以重用的槽位或创建新槽位
                reuse_index = None
                for idx, proc_info in enumerate(self.pre_started_processes):
                    if proc_info['process'].poll() is not None:  # 进程已经结束
                        reuse_index = idx
                        break
                
                if reuse_index is not None:
                    # 重用现有槽位
                    slot_index = reuse_index
                else:
                    # 创建新槽位
                    slot_index = len(self.pre_started_processes)
                
                # 创建新的占位进程
                placeholder_cmd = ["sudo", "perf", "stat", "-a", "-e", self.events_str, 
                                 "-o", f"/tmp/perf_placeholder_{slot_index}_{os.getpid()}.txt", "-p", "1"]
                
                try:
                    proc = subprocess.Popen(placeholder_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    
                    if reuse_index is not None:
                        # 更新现有槽位
                        self.pre_started_processes[reuse_index].update({
                            'process': proc,
                            'in_use': False,
                            'placeholder_file': f"/tmp/perf_placeholder_{slot_index}_{os.getpid()}.txt"
                        })
                    else:
                        # 添加新槽位
                        self.pre_started_processes.append({
                            'process': proc,
                            'index': slot_index,
                            'in_use': False,
                            'placeholder_file': f"/tmp/perf_placeholder_{slot_index}_{os.getpid()}.txt"
                        })
                    
                    logging.info(f"补充预启动进程 {slot_index}: PID {proc.pid}")
                    time.sleep(0.05)  # 短暂间隔
                except Exception as e:
                    logging.error(f"补充预启动进程 {slot_index} 失败: {e}")
                    
        except Exception as e:
            logging.error(f"补充预启动池时出错: {e}")


class DynamicPerfRecordMonitor:
    """动态perf record监控器，支持进程PID变化时自动重启perf record"""
    
    def __init__(self, output_file, cgroup_name_param, sample_freq=999, events=None):
        self.output_file = output_file
        self.cgroup_name_param = cgroup_name_param
        self.sample_freq = sample_freq
        self.events = events or ["cpu-clock"]
        self.perf_processes = []
        self.monitoring_thread = None
        self.stop_event = threading.Event()
        self.current_pids = set()
        self.output_counter = 0
        
    def start_monitoring(self):
        """开始动态监控"""
        logging.info("初始化动态perf record监控")
        
        # 获取当前PID并启动初始监控
        self.current_pids = set(get_cgroup_pids(self.cgroup_name_param))
        
        if self.current_pids:
            initial_proc = self._start_perf_record_for_pids(self.current_pids)
            if initial_proc:
                self.perf_processes.append(initial_proc)
                logging.info(f"为初始进程启动perf record监控，PID: {initial_proc.pid}")
        else:
            logging.warning("未找到初始进程，将等待新进程出现")
        
        # 启动动态监控线程
        self.monitoring_thread = threading.Thread(target=self._monitor_pid_changes)
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()
        
        return self.perf_processes[0] if self.perf_processes else None
    
    def _get_output_file(self):
        """获取输出文件名（支持多个输出文件）"""
        if self.output_counter == 0:
            return self.output_file
        else:
            base, ext = os.path.splitext(self.output_file)
            return f"{base}_{self.output_counter}{ext}"
    
    def _start_perf_record_for_pids(self, pids):
        """为指定的PID列表启动perf record"""
        if not pids:
            return None
            
        pid_list = ",".join(str(pid) for pid in sorted(pids))
        events_str = ",".join(self.events)
        
        cmd = ["sudo", "perf", "record", "-e", events_str, 
               "-F", str(self.sample_freq), "-o", self._get_output_file(), 
               "-p", pid_list]
        
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            logging.info(f"为PID {pid_list} 启动perf record监控，进程PID: {proc.pid}")
            self.output_counter += 1
            return proc
        except Exception as e:
            logging.error(f"启动perf record失败: {e}")
            return None
    
    def _monitor_pid_changes(self):
        """监控PID变化并动态调整perf record进程"""
        logging.info("开始动态PID监控线程（perf record）")
        last_check_time = time.time()
        
        while not self.stop_event.is_set():
            try:
                time.sleep(0.2)
                
                current_time = time.time()
                if current_time - last_check_time < 0.5:
                    continue
                last_check_time = current_time
                
                new_pids = set(get_cgroup_pids(self.cgroup_name_param))
                
                if new_pids != self.current_pids:
                    added_pids = new_pids - self.current_pids
                    removed_pids = self.current_pids - new_pids
                    
                    if added_pids:
                        logging.info(f"检测到新进程（perf record）: {sorted(added_pids)}")
                        new_proc = self._start_perf_record_for_pids(added_pids)
                        if new_proc:
                            self.perf_processes.append(new_proc)
                    
                    if removed_pids:
                        logging.info(f"检测到进程退出（perf record）: {sorted(removed_pids)}")
                    
                    self.current_pids = new_pids
                    
            except Exception as e:
                logging.error(f"PID监控线程出错（perf record）: {e}")
        
        logging.info("PID监控线程结束（perf record）")
    
    def stop_monitoring(self):
        """停止所有监控"""
        logging.info("停止动态perf record监控")
        
        # 停止监控线程
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            self.stop_event.set()
            self.monitoring_thread.join(timeout=5)
        
        # 停止所有perf进程
        for i, proc in enumerate(self.perf_processes):
            if proc and proc.poll() is None:
                try:
                    logging.info(f"停止perf record进程 {i+1}/{len(self.perf_processes)} (PID: {proc.pid})")
                    terminate_perf_process(proc.pid, 'record')
                except Exception as e:
                    logging.error(f"停止perf record进程时出错: {e}")


# 获取cgroup的cpuset.cpus值
def get_cgroup_cpuset(cgroup_name=CGROUP_NAME):
    """获取指定cgroup的cpuset.cpus值"""
    cgroup_path = "/sys/fs/cgroup"
    cpuset_file = f"{cgroup_path}/{cgroup_name}/cpuset.cpus"
    
    try:
        if os.path.exists(cpuset_file):
            with open(cpuset_file, 'r') as f:
                cpuset = f.read().strip()
                logging.info(f"从{cpuset_file}读取到cpuset.cpus值: {cpuset}")
                return cpuset
        else:
            logging.warning(f"cpuset文件不存在: {cpuset_file}")
    except Exception as e:
        logging.error(f"读取cpuset.cpus值时出错: {e}")
    
    # 如果无法读取，返回默认值"ALL"
    return "ALL"

# 解析cpuset.cpus字符串为CPU列表
def parse_cpuset(cpuset_str):
    """解析cpuset.cpus字符串(如"0-3,5,7-9")为CPU列表"""
    if cpuset_str == "ALL":
        return ["ALL"]
    
    cpu_list = []
    parts = cpuset_str.split(',')
    
    for part in parts:
        if '-' in part:
            start, end = map(int, part.split('-'))
            cpu_list.extend(range(start, end + 1))
        else:
            cpu_list.append(int(part))
    
    return [str(cpu) for cpu in cpu_list]

def generate_sql_content(data_set, concurrent, clusters, index_type):
    """
    为测试生成SQL内容（不生成实际文件）
    
    参数：
        data_set: 数据集名称
        concurrent: 并发数
        clusters: 簇数（对IVF-Flat索引有效）
        index_type: 索引类型（'hnsw'或'ivfflat'）
    
    返回：
        tuple: (init_sql_content, index_sql_content, result_dir)
    """
    # 获取数据集对应的表名
    if data_set not in DATASET_TABLE_MAPPING:
        raise ValueError(f"未知的数据集: {data_set}，支持的数据集有: {list(DATASET_TABLE_MAPPING.keys())}")
    
    table_name = DATASET_TABLE_MAPPING[data_set]
    
    # 如果是ivfflat索引，获取数据集的默认簇数（如果没有手动指定）
    if index_type.lower() == 'ivfflat' and clusters == 100 and data_set in DATASET_CLUSTERS_MAPPING:
        # 只在使用默认值(100)的情况下才替换为数据集对应的默认值
        clusters = DATASET_CLUSTERS_MAPPING[data_set]
        logging.info(f"数据集 {data_set} 的IVF-Flat索引使用推荐簇数: {clusters}")
    
    logging.info(f"数据集 {data_set} 对应的表名: {table_name}")
    
    # 生成init.sql内容
    init_sql_content = INIT_SQL_TEMPLATE.format(table_name=table_name)
    
    # 根据索引类型生成对应的SQL内容
    if index_type.lower() == 'hnsw':
        index_sql_content = HNSW_INDEX_CREATE_TEMPLATE.format(
            concurrent=concurrent,
            table_name=table_name,
            index_type=index_type.lower(),
            ef_construction=HNSW_EF_CONSTRUCTION
        )
    elif index_type.lower() == 'ivfflat':
        index_sql_content = IVFFLAT_INDEX_CREATE_TEMPLATE.format(
            concurrent=concurrent, 
            table_name=table_name,
            clusters=clusters
        )
    else:
        raise ValueError(f"不支持的索引类型: {index_type}，支持的类型有: 'hnsw', 'ivfflat'")
    
    logging.info(f"已生成SQL内容用于测试")
    
    return init_sql_content, index_sql_content

# Logging and result files
results_dir = None
current_time = None
log_file = None
mpstat_file = None
smem_file = None
vmstat_file = None

################ Data Structures ##################
results = []
stop_recording = threading.Event()
mpstat_proc = None
vmstat_proc = None


################ Logging Setup ##################
def setup_logging():
    global log_file
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        force=True
    )
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    logging.getLogger('').addHandler(console_handler)
    logging.info("Logging setup complete.")


################ Performance Monitoring ##################
def record_mpstat():
    global mpstat_proc
    logging.info("Starting mpstat recording.")
    
    # 获取cgroup的cpuset.cpus值
    cpuset = get_cgroup_cpuset(CGROUP_NAME)
    cpu_list = parse_cpuset(cpuset)
    logging.info(f"将监控以下CPU核心: {cpu_list}")
    
    # 构建mpstat命令，根据cgroup的cpuset.cpus指定要监控的CPU核心
    mpstat_cmd = ["mpstat"]
    
    if cpu_list == ["ALL"]:
        mpstat_cmd.extend(["-P", "ALL"])
        logging.info("监控所有CPU核心")
    else:
        # 对于特定的CPU核心，使用逗号分隔的列表
        cpu_param = ",".join(cpu_list)
        mpstat_cmd.extend(["-P", cpu_param])
        logging.info(f"仅监控以下CPU核心: {cpu_param}")
    
    # 添加采样间隔
    mpstat_cmd.append("1")
    
    logging.info(f"执行mpstat命令: {' '.join(mpstat_cmd)}")
    
    # 初始化文件计数器
    file_counter = 0
    current_file = mpstat_file
    
    writer = None
    f = None
    
    try:
        f = open(current_file, "w", newline='', encoding='utf-8')
        writer = csv.writer(f)
        writer.writerow(["timestamp", "CPU", "%usr", "%nice", "%sys", "%iowait",
                         "%irq", "%soft", "%steal", "%guest", "%gnice", "%idle"])
        
        mpstat_proc = subprocess.Popen(mpstat_cmd, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True)
        
        for line in iter(mpstat_proc.stdout.readline, ''):
            if stop_recording.is_set():
                break
                
            line = line.strip()
            if not line or line.startswith(("Linux", "Average:")):
                continue
            
            # 处理包含时间戳的行（如 11:37:00 PM）和不包含时间戳的行
            parts = line.split()
            if len(parts) < 12:
                continue

            # 检查第一个元素是否包含时间（如 11:37:00 PM 或 23:38:34）
            first_part = parts[0]
            if ":" in first_part:  # 包含时间戳
                # 检查是否有 AM/PM 格式
                if len(parts) >= 13 and (parts[1] == "AM" or parts[1] == "PM"):
                    # 格式为 "11:37:00 PM all ..."
                    cpu_index = 2
                else:
                    # 格式为 "23:38:34 all ..."
                    cpu_index = 1
            else:
                # 没有时间戳，直接从第一个元素开始
                cpu_index = 0
            
            # 检查 CPU 列
            if parts[cpu_index] == "CPU":
                continue
            
            # 提取 CPU 和性能数据
            cpu = parts[cpu_index]
            perf_data = parts[cpu_index+1:]
            
            # 确保我们有足够的性能数据列
            if len(perf_data) < 10:
                logging.warning(f"Insufficient performance data columns: {line}")
                continue
            
            try:
                timestamp = datetime.now(shanghai_tz).timestamp()
                writer.writerow([timestamp, cpu] + perf_data)
                # 检查文件大小，如果超过阈值则轮转
                f.flush()
                if os.path.getsize(current_file) > MAX_MPSTAT_FILE_SIZE:
                    f.close()
                    file_counter += 1
                    # 创建新文件名，基于原始文件名添加序号
                    base_name, ext = os.path.splitext(mpstat_file)
                    current_file = f"{base_name}_{file_counter}{ext}"
                    logging.info(f"Rotating mpstat file to: {current_file}")
                    
                    f = open(current_file, "w", newline='', encoding='utf-8')
                    writer = csv.writer(f)
                    writer.writerow(["timestamp", "CPU", "%usr", "%nice", "%sys", "%iowait",
                                    "%irq", "%soft", "%steal", "%guest", "%gnice", "%idle"])
            except Exception as e:
                logging.error(f"Error parsing mpstat line: {e}")
    finally:
        if f:
            f.close()
        if mpstat_proc and mpstat_proc.poll() is None:
            mpstat_proc.terminate()
        logging.info("mpstat recording stopped.")


def record_smem():
    logging.info("Starting smem recording.")
    
    # 初始化文件计数器
    file_counter = 0
    current_file = smem_file
    
    writer = None
    f = None
    
    try:
        f = open(current_file, "w", newline='', encoding='utf-8')
        writer = csv.writer(f)
        writer.writerow(["timestamp", "postgres_uss_mb", "postgres_pss_mb", "postgres_rss_mb"])
        
        while not stop_recording.is_set():
            try:
                output = subprocess.check_output(["smem", "-u", "-w",], text=True)
                uss_total = 0
                pss_total = 0
                rss_total = 0
                for line in output.splitlines():
                    if PG_USER in line:
                        parts = line.strip().split()
                        if len(parts) >= 6:  # 确保有足够的列
                            # 根据smem -u -w输出，列分别是：User Count Swap USS PSS RSS
                            uss_total += int(parts[3])  # USS列
                            pss_total += int(parts[4])  # PSS列
                            rss_total += int(parts[5])  # RSS列
                writer.writerow([
                    datetime.now(shanghai_tz).timestamp(),
                    uss_total / 1024,  # 转换为MB
                    pss_total / 1024,  # 转换为MB
                    rss_total / 1024  # 转换为MB
                ])
                f.flush()
                
                # 检查文件大小，如果超过阈值则轮转
                if os.path.getsize(current_file) > MAX_SMEM_FILE_SIZE:
                    f.close()
                    file_counter += 1
                    # 创建新文件名，基于原始文件名添加序号
                    base_name, ext = os.path.splitext(smem_file)
                    current_file = f"{base_name}_{file_counter}{ext}"
                    logging.info(f"Rotating smem file to: {current_file}")
                    
                    f = open(current_file, "w", newline='', encoding='utf-8')
                    writer = csv.writer(f)
                    writer.writerow(["timestamp", "postgres_uss_mb", "postgres_pss_mb", "postgres_rss_mb"])
            except Exception as e:
                logging.error(f"Error in smem recording: {str(e)}")
            time.sleep(2)
    finally:
        if f:
            f.close()
        logging.info("smem recording stopped.")


def record_vmstat():
    """记录系统的vmstat数据"""
    global vmstat_proc
    logging.info("Starting vmstat recording.")
    
    # 初始化文件计数器
    file_counter = 0
    current_file = vmstat_file
    
    writer = None
    f = None
    
    try:
        f = open(current_file, "w", newline='', encoding='utf-8')
        writer = csv.writer(f)
        writer.writerow(["timestamp", "r", "b", "swpd", "free", "buff", "cache", "si", "so", 
                       "bi", "bo", "in", "cs", "us", "sy", "id", "wa", "st"])
        
        # 启动vmstat进程
        vmstat_cmd = ["vmstat", "1"]
        vmstat_proc = subprocess.Popen(vmstat_cmd, stdout=subprocess.PIPE, 
                                     stderr=subprocess.PIPE, text=True, 
                                     universal_newlines=True, bufsize=1)
        
        # 跳过第一行标题
        vmstat_proc.stdout.readline()  # 第一行是标题
        vmstat_proc.stdout.readline()  # 第二行是列名
        
        for line in iter(vmstat_proc.stdout.readline, ''):
            if stop_recording.is_set():
                break
                
            line = line.strip()
            if not line:
                continue
            
            try:
                parts = line.split()
                if len(parts) < 17:  # vmstat应该有至少17列
                    continue
                
                timestamp = datetime.now(shanghai_tz).timestamp()
                
                # 数据格式：r, b, swpd, free, buff, cache, si, so, bi, bo, in, cs, us, sy, id, wa, st
                writer.writerow([timestamp] + parts)
                
                # 检查文件大小，如果超过阈值则轮转
                f.flush()
                if os.path.getsize(current_file) > MAX_VMSTAT_FILE_SIZE:
                    file_counter += 1
                    logging.info(f"vmstat文件大小超过{MAX_VMSTAT_FILE_SIZE/1024/1024}MB，轮转到新文件")
                    f.close()
                    current_file = vmstat_file.replace(".csv", f"_{file_counter}.csv")
                    f = open(current_file, "w", newline='', encoding='utf-8')
                    writer = csv.writer(f)
                    writer.writerow(["timestamp", "r", "b", "swpd", "free", "buff", "cache", "si", "so", 
                                   "bi", "bo", "in", "cs", "us", "sy", "id", "wa", "st"])
            except Exception as e:
                logging.error(f"vmstat数据处理错误: {e}")
    
    except Exception as e:
        logging.error(f"vmstat记录失败: {e}")
    finally:
        if vmstat_proc and vmstat_proc.poll() is None:
            vmstat_proc.terminate()
            try:
                vmstat_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                vmstat_proc.kill()
        if f:
            f.close()
    
    logging.info("vmstat recording stopped.")


################ Process Management ##################
def start_performance_monitoring(enable_smem=True, enable_vmstat=False):
    logging.info("Starting performance monitoring threads.")
    threads = []
    
    # 始终启动mpstat监控
    mpstat_thread = threading.Thread(target=record_mpstat)
    mpstat_thread.start()
    threads.append(mpstat_thread)
    
    # 可选启动smem监控
    smem_thread = None
    if enable_smem:
        smem_thread = threading.Thread(target=record_smem)
        smem_thread.start()
        threads.append(smem_thread)
    
    # 可选启动vmstat监控
    vmstat_thread = None
    if enable_vmstat:
        vmstat_thread = threading.Thread(target=record_vmstat)
        vmstat_thread.start()
        threads.append(vmstat_thread)
    
    return threads


def stop_performance_monitoring(threads):
    global mpstat_proc, vmstat_proc
    logging.info("Stopping performance monitoring.")
    stop_recording.set()
    
    # 停止mpstat进程
    if mpstat_proc and mpstat_proc.poll() is None:
        try:
            logging.info(f"Terminating mpstat process (PID: {mpstat_proc.pid})")
            mpstat_proc.terminate()
            try:
                mpstat_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                mpstat_proc.kill()
                logging.warning("Had to kill mpstat process forcefully.")
        except Exception as e:
            logging.error(f"Error stopping mpstat process: {e}")
    
    # 停止vmstat进程
    if vmstat_proc and vmstat_proc.poll() is None:
        try:
            logging.info(f"Terminating vmstat process (PID: {vmstat_proc.pid})")
            vmstat_proc.terminate()
            try:
                vmstat_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                vmstat_proc.kill()
                logging.warning("Had to kill vmstat process forcefully.")
        except Exception as e:
            logging.error(f"Error stopping vmstat process: {e}")
    
    # 等待所有线程结束
    for i, thread in enumerate(threads):
        if thread and thread.is_alive():
            thread_type = "unknown"
            if thread._target == record_mpstat:
                thread_type = "mpstat"
            elif thread._target == record_smem:
                thread_type = "smem"
            elif thread._target == record_vmstat:
                thread_type = "vmstat"
                
            logging.info(f"Waiting for {thread_type}_thread to finish...")
            thread.join(timeout=10)
            if thread.is_alive():
                logging.warning(f"{thread_type}_thread still running")


################ Perf Recording ##################
def record_perf(index_sql, result_dir, enable_perf_record=False, enable_perf_stat=False, is_file=False):
    """
    对索引创建过程进行性能记录
    
    参数：
        index_sql_file: 索引创建SQL文件路径
        result_dir: 结果保存目录
        enable_perf_record: 是否启用perf record记录，默认为False
        enable_perf_stat: 是否启用perf stat记录，默认为True
        
    返回：
        perf_stat_file: perf stat输出文件路径（如果启用）
        perf_record_file: perf record输出文件路径（如果启用）
        time_range: (开始时间, 结束时间)元组
    """
    if is_file:
        logging.info(f"开始对 {index_sql} 执行性能记录（先执行SQL，5秒后启动perf）")
        sql_filename = os.path.basename(index_sql).replace('.sql', '')
    else:
        logging.info("开始对SQL内容执行性能记录（先执行SQL，5秒后启动perf）")
        sql_filename = f"index_{global_index_type.lower()}"
    timestamp = datetime.now(shanghai_tz).strftime('%Y%m%d_%H%M%S')

    perf_record_file = os.path.join(result_dir, f"perf_record_{sql_filename}_{timestamp}.data") if enable_perf_record else None
    perf_stat_file = os.path.join(result_dir, f"perf_stat_{sql_filename}_{timestamp}.txt") if enable_perf_stat else None

    # 构建psql命令
    sql_param = ["-f", index_sql] if is_file else ["-c", index_sql]
    psql_cmd = [
        os.path.join(pg_dir, "bin", "psql"),
        "-h", "127.0.0.1", "-p", PG_PORT, "-U", PG_USER,
        "-d", PG_DB
    ] + sql_param

    stat_monitor = None
    record_monitor = None
    perf_stat_proc = None
    start_time = datetime.now(shanghai_tz).timestamp()
    end_time = start_time
    execution_time = 0.0

    try:
        # 1) 先启动SQL（异步）
        if is_file:
            logging.info(f"开始执行SQL文件: {index_sql}")
        else:
            logging.info("开始执行SQL内容")
        psql_proc = subprocess.Popen(psql_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        start_time = datetime.now(shanghai_tz).timestamp()

        # 2) 延迟3秒再启动perf监控
        logging.info("SQL已启动，延迟3秒后启动perf监控...")
        time.sleep(3)

        # 3) 启动perf stat（动态/静态自适应）
        if enable_perf_stat and perf_stat_file:
            stat_events = [
                "cpu-clock", "cycles", "instructions","L1-dcache-load-misses", "L1-dcache-loads",
                "cache-misses", "cache-references"
            ]
            stat_events_str = ','.join(stat_events)
            _, use_pid_mode = build_adaptive_perf_stat_command(stat_events_str, perf_stat_file, CGROUP_NAME, SUPPORT_PERF_STAT_G)
            if use_pid_mode:
                logging.info("启动动态perf stat监控器（PID模式）")
                stat_monitor = DynamicPerfStatMonitor(stat_events_str, perf_stat_file, CGROUP_NAME, SUPPORT_PERF_STAT_G)
                perf_stat_proc = stat_monitor.start_monitoring()
                if perf_stat_proc:
                    logging.info(f"动态perf stat已启动，PID: {perf_stat_proc.pid}")
                time.sleep(2)
            else:
                logging.info("启动静态perf stat监控（cgroup模式）")
                perf_stat_cmd = build_perf_stat_command(stat_events_str, perf_stat_file, CGROUP_NAME, SUPPORT_PERF_STAT_G)
                perf_stat_proc = subprocess.Popen(perf_stat_cmd)
                logging.info(f"已启动perf stat，PID: {perf_stat_proc.pid}")
                logging.info(f"perf stat命令: {' '.join(perf_stat_cmd)}")
                time.sleep(1)

        # 4) 启动perf record（动态PID追踪）
        if enable_perf_record and perf_record_file:
            logging.info("启动动态perf record监控器（PID模式，去除 -a/-u）")
            record_monitor = DynamicPerfRecordMonitor(perf_record_file, CGROUP_NAME, sample_freq=999, events=["cpu-clock"]) 
            record_monitor.start_monitoring()

        # 5) 等待SQL结束
        rc = psql_proc.wait()
        if rc != 0:
            logging.error(f"SQL执行失败: {psql_proc.stderr.read() if psql_proc.stderr else ''}")
        else:
            logging.info("SQL执行完成")
        end_time = datetime.now(shanghai_tz).timestamp()
        execution_time = end_time - start_time

        # 6) 尾部等待，确保数据写盘
        time.sleep(2)

    except Exception as e:
        logging.error(f"执行期间出错: {e}")
        end_time = datetime.now(shanghai_tz).timestamp()
        execution_time = end_time - start_time
    finally:
        # 7) 停止perf监控（优雅）
        try:
            if record_monitor:
                logging.info("停止动态perf record监控器")
                record_monitor.stop_monitoring()
        except Exception as e:
            logging.error(f"停止perf record监控器出错: {e}")
        try:
            if stat_monitor:
                logging.info("停止动态perf stat监控器")
                stat_monitor.stop_monitoring()
            elif perf_stat_proc and perf_stat_proc.pid:
                logging.info(f"停止perf stat进程 (PID: {perf_stat_proc.pid})")
                terminate_perf_process(perf_stat_proc.pid, 'stat')
        except Exception as e:
            logging.error(f"停止perf stat出错: {e}")

    return perf_stat_file, perf_record_file, (start_time, end_time), execution_time


def _stop_perf_trace_recording(pid=None):
    """停止指定的perf trace记录进程，确保正确终止并保存数据"""
    logging.info("正在终止perf trace进程...")
    
    if pid:
        # 使用通用函数终止指定的perf trace进程
        try:
            result = terminate_perf_process(pid, 'trace')
            if result:
                logging.info(f"成功终止perf trace进程 (PID: {pid})")
            else:
                logging.warning(f"无法终止perf trace进程 (PID: {pid})")
        except Exception as e:
            logging.error(f"终止perf trace进程时出错: {e}")
    else:
        logging.warning("未提供perf trace进程PID，无法终止特定进程")
        
    return True


# 终止指定的perf进程
def terminate_perf_process(pid, perf_type='perf', timeout=10):
    """
    通用函数用于终止指定PID的perf进程
    
    参数：
        pid: 要终止的perf进程PID
        perf_type: perf进程类型（'perf', 'record', 'trace', 'stat'）
        timeout: 等待进程终止的最大秒数
    
    返回：
        bool: 进程是否成功终止
    """
    if not pid:
        logging.warning(f"未提供有效的perf进程PID")
        return False
    
    logging.info(f"正在终止perf {perf_type}进程 (PID: {pid})...")
    
    # 验证这是一个真正的perf进程，避免终止非目标进程
    try:
        # 使用ps命令获取进程信息
        cmd_info = subprocess.run(
            ['sudo', 'ps', '-p', str(pid), '-o', 'cmd='],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False
        )
        
        cmd_output = cmd_info.stdout.strip()
        
        # 检查进程是否存在
        process_exists = cmd_info.returncode == 0
        if not process_exists:
            logging.warning(f"PID {pid}的进程不存在或无法访问")
            return True  # 进程不存在，视为已终止
        
        # 检查是否为僵尸进程
        is_defunct = '<defunct>' in cmd_output
        if is_defunct:
            logging.warning(f"PID {pid}是一个僵尸进程: {cmd_output}")
            # 对于僵尸进程，我们需要杀死其父进程或者等待父进程回收它
            # 这里我们尝试先用SIGKILL信号
            subprocess.run(['sudo', 'kill', '-9', str(pid)], check=False)
            return True
        
        # 验证进程是否为所需类型的perf
        # 对于sudo启动的进程，cmd可能包含sudo，所以不应该仅检查'perf'
        if not ('perf' in cmd_output or 'sudo' in cmd_output):
            logging.warning(f"PID {pid}不是一个perf进程: {cmd_output}")
            return False
        
        # 放宽对perf类型的验证，因为cmd_output可能是'sudo bash -c ...'这样的形式
        # 我们只需确认是一个进程并正确清理即可
    except Exception as e:
        logging.error(f"验证perf进程失败: {e}")
        # 继续尝试终止该进程，即使验证失败
    
    try:
        # 发送SIGINT信号
        logging.info(f"发送SIGINT信号到PID: {pid}")
        subprocess.run(['sudo', 'kill', '-SIGINT', str(pid)], check=False)
        
        # 给进程一些时间来响应SIGINT信号并完成数据写入
        terminated = False
        for i in range(timeout):
            try:
                # 检查进程是否存在
                check_proc = subprocess.run(
                    ['sudo', 'ps', '-p', str(pid)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False
                )
                
                # 如果返回码非0，则进程已经终止
                if check_proc.returncode != 0:
                    logging.info(f"perf进程 {pid} 已终止 ({i}秒)")
                    terminated = True
                    break
            except Exception:
                pass  # 忽略检查错误，继续等待
            
            time.sleep(1)
            if i % 5 == 0:  # 每5秒记录一次日志
                logging.info(f"等待perf进程 {pid} 终止... ({i}秒)")
        
        # 如果进程仍然存在，使用SIGTERM
        if not terminated:
            logging.warning(f"perf进程 {pid} 未响应SIGINT，尝试使用SIGTERM...")
            subprocess.run(['sudo', 'kill', '-SIGTERM', str(pid)], check=False)
            
            # 等待5秒
            time.sleep(3)
            
            # 再次检查进程是否存在
            check_proc = subprocess.run(
                ['sudo', 'ps', '-p', str(pid)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False
            )
            
            # 如果返回码为0，则进程仍然存在，使用SIGKILL
            if check_proc.returncode == 0:
                logging.warning(f"perf进程 {pid} 仍未终止，使用SIGKILL强制终止...")
                subprocess.run(['sudo', 'kill', '-9', str(pid)], check=False)
                
                # 等待2秒后检查最终状态
                time.sleep(2)
                
                # 检查进程是否仍然存在
                final_check = subprocess.run(
                    ['sudo', 'ps', '-p', str(pid)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False
                )
                
                if final_check.returncode == 0:
                    logging.error(f"无法终止perf进程 {pid}，可能需要手动清理")
                    return False
        
        # 尝试找到并清理所有相关的僵尸进程
        try:
            # 查找所有可能相关的僵尸进程
            zombie_check = subprocess.run(
                ['sudo', 'ps', 'aux', '|', 'grep', 'defunct', '|', 'grep', 'perf'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                shell=True,
                check=False
            )
            if zombie_check.stdout:
                logging.warning(f"发现可能的perf僵尸进程: {zombie_check.stdout}")
                # 这里我们不对僵尸进程采取进一步操作，因为僵尸进程只能由父进程回收
        except Exception as ze:
            logging.error(f"检查僵尸进程时出错: {ze}")
        
        return True
    except Exception as e:
        logging.error(f"终止perf进程 {pid} 时出错: {e}")
        return False


################ Data Analysis ##################
def collect_performance_data(start_time, end_time):
    """收集性能数据并返回三个参数：
    1. avg_total_cpu: 所有CPU核心的平均总利用率（%usr + %sys）
    2. avg_per_core: 每个CPU核心的平均利用率字典，包含标准差
    3. mem_usage: PostgreSQL进程的平均内存使用百分比
    """
    # 扩展时间窗口1秒确保数据覆盖
    start_time -= 1
    end_time += 1

    # 初始化数据结构
    total_cpu_utils = {"%usr": [], "%sys": []}
    core_utils = defaultdict(lambda: {"%usr": [], "%sys": []})
    mem_uss = []
    mem_pss = []
    mem_rss = []
    
    # 获取cgroup的cpuset.cpus值
    cpuset = get_cgroup_cpuset(CGROUP_NAME)
    cpu_list = parse_cpuset(cpuset)
    logging.info(f"分析以下CPU核心的性能数据: {cpu_list}")
    
    # 是否监控所有核心
    monitor_all_cores = (cpu_list == ["ALL"])

    # 处理mpstat数据 - 查找所有可能的轮转文件
    mpstat_files = []
    base_mpstat_file = mpstat_file
    mpstat_files.append(base_mpstat_file)
    
    # 查找所有可能的轮转文件
    base_name, ext = os.path.splitext(base_mpstat_file)
    i = 0
    while True:
        rotated_file = f"{base_name}_{i}{ext}"
        if os.path.exists(rotated_file):
            mpstat_files.append(rotated_file)
            i += 1
        else:
            break
    
    # 处理所有mpstat文件
    for curr_mpstat_file in mpstat_files:
        try:
            if os.path.exists(curr_mpstat_file):
                with open(curr_mpstat_file) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        ts = float(row['timestamp'])
                        if start_time <= ts <= end_time:
                            cpu = row['CPU']
                            
                            # 如果不是监控所有核心，则只处理在cpu_list中的核心
                            if not monitor_all_cores and cpu != 'all' and cpu not in cpu_list:
                                continue
                                
                            # 处理单个核心数据
                            if cpu != 'all':
                                core = f"core_{cpu}"
                                core_utils[core]["%usr"].append(float(row['%usr']))
                                core_utils[core]["%sys"].append(float(row['%sys']))
                                
                                # 将每个核心的数据也添加到总计中，而不是使用'all'行
                                if not monitor_all_cores and cpu in cpu_list:
                                    total_cpu_utils["%usr"].append(float(row['%usr']))
                                    total_cpu_utils["%sys"].append(float(row['%sys']))
                            # 只有在监控所有核心时才使用'all'行数据
                            elif monitor_all_cores:
                                total_cpu_utils["%usr"].append(float(row['%usr']))
                                total_cpu_utils["%sys"].append(float(row['%sys']))
        except Exception as e:
            logging.error(f"Error processing CPU data from {curr_mpstat_file}: {e}")

    # 处理smem数据 - 查找所有可能的轮转文件
    smem_files = []
    base_smem_file = smem_file
    smem_files.append(base_smem_file)
    
    # 查找所有可能的轮转文件
    base_name, ext = os.path.splitext(base_smem_file)
    i = 0
    while True:
        rotated_file = f"{base_name}_{i}{ext}"
        if os.path.exists(rotated_file):
            smem_files.append(rotated_file)
            i += 1
        else:
            break
    
    # 处理所有smem文件
    for curr_smem_file in smem_files:
        try:
            if os.path.exists(curr_smem_file):
                with open(curr_smem_file) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        ts = float(row['timestamp'])
                        if start_time <= ts <= end_time:
                            # 检查文件是否包含新格式的列
                            if 'postgres_uss_mb' in row and 'postgres_pss_mb' in row and 'postgres_rss_mb' in row:
                                mem_uss.append(float(row['postgres_uss_mb']))
                                mem_pss.append(float(row['postgres_pss_mb']))
                                mem_rss.append(float(row['postgres_rss_mb']))
                            # 兼容旧格式
                            elif 'postgres_mem_pct' in row:
                                # 旧格式只有一个内存指标，我们将其添加到所有三个列表中
                                value = float(row['postgres_mem_pct'])
                                mem_uss.append(value)
                                mem_pss.append(value)
                                mem_rss.append(value)
        except Exception as e:
            logging.error(f"Error processing memory data from {curr_smem_file}: {e}")

    # 计算所有CPU核心的平均利用率（显式转换为Python float）
    avg_total_cpu = {
        "%usr": round(float(np.mean(total_cpu_utils["%usr"])), 2) if total_cpu_utils["%usr"] else 0.0,
        "%sys": round(float(np.mean(total_cpu_utils["%sys"])), 2) if total_cpu_utils["%sys"] else 0.0,
        "%total": round(float(np.mean(total_cpu_utils["%usr"]) + np.mean(total_cpu_utils["%sys"])), 2) if total_cpu_utils["%usr"] and total_cpu_utils["%sys"] else 0.0
    }

    # 收集所有核心的总利用率数据，用于计算全局标准差
    all_cores_total_util = []
    for core, metrics in core_utils.items():
        total_util = [u + s for u, s in zip(metrics["%usr"], metrics["%sys"])]
        all_cores_total_util.extend(total_util)
    
    # 计算所有核心总利用率的全局标准差
    global_std_total = round(float(np.std(all_cores_total_util)), 2) if all_cores_total_util else 0.0

    # 计算每个核心的指标（显式类型转换）
    avg_per_core = {}
    for core, metrics in core_utils.items():
        avg_usr = round(float(np.mean(metrics["%usr"])), 2) if metrics["%usr"] else 0.0
        avg_sys = round(float(np.mean(metrics["%sys"])), 2) if metrics["%sys"] else 0.0
        total_util = [u + s for u, s in zip(metrics["%usr"], metrics["%sys"])]
        # 使用每个核心自己的数据计算局部标准差
        local_std_total = round(float(np.std(total_util)), 2) if total_util else 0.0
        avg_per_core[core] = {
            "%usr": avg_usr,
            "%sys": avg_sys,
            "%total": avg_usr + avg_sys,
            "%std": local_std_total,  # 保留局部标准差
            "%global_std": global_std_total  # 添加全局标准差
        }
    
    # 计算内存使用情况
    mem_usage_uss = round(float(np.mean(mem_uss)), 2) if mem_uss else 0.0
    mem_usage_pss = round(float(np.mean(mem_pss)), 2) if mem_pss else 0.0
    mem_usage_rss = round(float(np.mean(mem_rss)), 2) if mem_rss else 0.0

    # 验证数据完整性
    logging.info(f"Collected {len(total_cpu_utils['%usr'])} CPU samples from {len(mpstat_files)} mpstat files")
    logging.info(f"Collected {len(mem_uss)} USS memory samples, {len(mem_pss)} PSS memory samples, {len(mem_rss)} RSS memory samples from {len(smem_files)} smem files")
    logging.info(f"Detected {len(core_utils)} CPU cores")
    logging.info(f"Memory usage (MB): USS={mem_usage_uss}, PSS={mem_usage_pss}, RSS={mem_usage_rss}")
    
    # 添加监控的CPU核心信息
    monitored_cores_info = {
        "cpuset": cpuset,
        "monitored_cores": len(core_utils)
    }

    return avg_total_cpu, avg_per_core, mem_usage_uss, mem_usage_pss, mem_usage_rss, monitored_cores_info


################ Main Logic ##################
def execute_sql(sql_content, is_file=False):
    """
    执行SQL内容或SQL文件
    
    参数：
        sql_content: SQL内容字符串或SQL文件路径
        is_file: 是否为文件路径，默认为False（即直接执行SQL内容）
    
    返回：
        bool: 执行是否成功
    """
    if is_file:
        logging.info(f"执行SQL文件: {sql_content}")
        sql_param = ["-f", sql_content]
    else:
        logging.info("执行SQL内容")
        sql_param = ["-c", sql_content]
    
    try:
        psql_cmd = [
            os.path.join(pg_dir, "bin", "psql"),
            "-h", "127.0.0.1", "-p", PG_PORT, "-U", PG_USER,
            "-d", PG_DB
        ] + sql_param
        
        result = subprocess.run(psql_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logging.error(f"SQL执行失败: {result.stderr}")
            return False
        return True
    except Exception as e:
        logging.error(f"执行SQL时出错: {e}")
        return False


def parse_perf_stat(file_path):
    """
    解析perf stat的输出文件，提取事件数据和时间消耗。

    参数：
        file_path (str): perf stat输出文件的路径。

    返回：
        dict: 包含执行时间和事件数据的字典。
    """
    if not os.path.exists(file_path):
        logging.error(f"perf stat文件不存在: {file_path}")
        return {}
    
    result = {}
    duration = 0
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 提取时间信息
        time_match = re.search(r'([\d\.]+)\s+seconds time elapsed', content)
        if time_match:
            duration = float(time_match.group(1))
            result["duration"] = duration
        
        # 提取事件数据
        lines = content.split('\n')
        for line in lines:
            # 跳过空行和注释行
            if not line.strip() or line.strip().startswith('#'):
                continue
            
            # 匹配事件行
            match = re.search(r'\s*([\d,\.]+)\s+([\w-]+)\s+.*', line)
            if match:
                value_str = match.group(1).replace(',', '')
                try:
                    # 对于大数值，保存为字符串格式以避免科学记数法
                    value = float(value_str)
                    event_name = match.group(2)
                    
                    # 如果数值很大（超过1e12），保存为字符串
                    if value >= 1e12:
                        result[event_name] = value_str
                    else:
                        result[event_name] = value
                except ValueError:
                    continue
        
        logging.info(f"成功解析perf stat文件，执行时间: {duration} 秒")
        return result
    except Exception as e:
        logging.error(f"Error parsing perf stat file {file_path}: {e}")
        return {}


def parse_merged_perf_stat(file_path):
    """
    解析合并的perf stat输出文件，聚合所有监控进程的数据
    
    参数：
        file_path (str): 合并的perf stat输出文件路径
    
    返回：
        dict: 包含聚合后的事件数据和时间消耗的字典
    """
    if not os.path.exists(file_path):
        logging.error(f"合并的perf stat文件不存在: {file_path}")
        return {}
    
    aggregated_result = {}
    total_duration = 0
    file_count = 0
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 分割各个文件的内容
        file_sections = content.split('# === 文件')
        
        for section in file_sections:
            if not section.strip():
                continue
                
            # 提取时间信息
            time_match = re.search(r'([\d\.]+)\s+seconds time elapsed', section)
            if time_match:
                duration = float(time_match.group(1))
                total_duration += duration
                file_count += 1
                
                # 提取事件数据
                lines = section.split('\n')
                for line in lines:
                    # 跳过空行和注释行
                    if not line.strip() or line.strip().startswith('#'):
                        continue
                    
                    # 匹配事件行
                    match = re.search(r'\s*([\d,\.]+)\s+([\w-]+)\s+.*', line)
                    if match:
                        value_str = match.group(1).replace(',', '')
                        try:
                            value = float(value_str)
                            event_name = match.group(2)
                            
                            # 聚合数据
                            if event_name in aggregated_result:
                                # 对于字符串值，需要转换为数值进行聚合
                                existing_value = aggregated_result[event_name]
                                if isinstance(existing_value, str):
                                    existing_value = float(existing_value)
                                aggregated_value = existing_value + value
                            else:
                                aggregated_value = value
                            
                            # 决定存储格式
                            if aggregated_value >= 1e12:
                                aggregated_result[event_name] = str(int(aggregated_value))
                            else:
                                aggregated_result[event_name] = aggregated_value
                                
                        except ValueError:
                            continue
        
        # 添加聚合的时间信息
        if file_count > 0:
            aggregated_result["total_duration"] = total_duration
            aggregated_result["avg_duration"] = total_duration / file_count
            aggregated_result["file_count"] = file_count
            
        # 添加一些特殊的计算指标
        if "cycles" in aggregated_result and "instructions" in aggregated_result:
            cycles = float(aggregated_result["cycles"]) if isinstance(aggregated_result["cycles"], str) else aggregated_result["cycles"]
            instructions = float(aggregated_result["instructions"]) if isinstance(aggregated_result["instructions"], str) else aggregated_result["instructions"]
            if cycles > 0:
                ipc = instructions / cycles
                aggregated_result["ipc"] = round(ipc, 4)
        
        if "cache-misses" in aggregated_result and "cache-references" in aggregated_result:
            cache_misses = float(aggregated_result["cache-misses"]) if isinstance(aggregated_result["cache-misses"], str) else aggregated_result["cache-misses"]
            cache_refs = float(aggregated_result["cache-references"]) if isinstance(aggregated_result["cache-references"], str) else aggregated_result["cache-references"]
            if cache_refs > 0:
                cache_miss_rate = (cache_misses / cache_refs) * 100
                aggregated_result["cache_miss_rate_percent"] = round(cache_miss_rate, 2)
        
        logging.info(f"成功解析合并perf stat文件，聚合了 {file_count} 个文件的数据")
        logging.info(f"总执行时间: {total_duration:.2f} 秒，平均执行时间: {total_duration/file_count if file_count > 0 else 0:.2f} 秒")
        
        return aggregated_result
        
    except Exception as e:
        logging.error(f"解析合并perf stat文件时出错 {file_path}: {e}")
        return {}


def parse_perf_report(perf_txt_file):
    function_calls = []
    pattern = re.compile(r'^\s*(\d+\.\d+)%\s+(\S+)\s+(\S+)\s+\[(\.|k)\]\s+(.*)$')

    with open(perf_txt_file, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or not line:
                continue
            match = pattern.match(line)
            if match:
                overhead, command, shared_object, symbol_type, symbol = match.groups()
                function_calls.append({
                    "Overhead": float(overhead),
                    "Command": command,
                    "Shared Object": shared_object,
                    "Symbol Type": symbol_type,
                    "Symbol": symbol.strip()
                })
                # logging.debug(f"Parsed function call: {overhead}% {command} {shared_object} {symbol.strip()}")
            if len(function_calls) >= 200:
                break

    if not function_calls:
        logging.warning(f"No function calls parsed from {perf_txt_file}")
    else:
        logging.info(f"Successfully parsed {len(function_calls)} function calls")
        # Sort function calls by overhead in descending order
        function_calls.sort(key=lambda x: x["Overhead"], reverse=True)

    return function_calls


def parse_strace_log(file_path):
    """解析perf trace日志文件，提取系统调用数据，解析使用-s参数的perf trace命令输出"""
    # 检查文件是否存在或为空
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        logging.warning(f"Perf trace 日志文件不存在或为空: {file_path}")
        return []
    
    try:
        # 添加文件大小日志
        file_size = os.path.getsize(file_path)
        logging.info(f"开始解析perf trace日志文件: {file_path}，文件大小: {file_size/1024/1024:.2f} MB")
        
        # 读取文件内容
        try:
            with open(file_path, 'r') as f:
                logging.info("正在读取perf trace文件内容...")
                content = f.read()
        except Exception as e:
            logging.error(f"读取perf trace文件内容时出错: {e}")
            return []

        if not content.strip():
            logging.warning(f"Perf trace 日志文件内容为空: {file_path}")
            return []
        
        logging.info(f"成功读取perf trace文件内容，长度: {len(content)} 字符")
        
        # 初始化结果字典
        results = {
            'syscalls': {},
            'total_calls': 0,
            'total_time': 0.0,
            'processes': {}
        }
        
        # 解析新的perf trace -s输出格式
        # 匹配进程块的正则表达式
        process_pattern = r'(\w+)\s+\((\d+)\),\s+(\d+)\s+events,\s+([\d.]+)%'
        
        # 直接按行处理文件，不再预先分割进程块
        lines = content.strip().split('\n')
        
        start_time = time.time()
        
        # 当前处理的进程信息
        current_process = None
        in_syscall_table = False
        header_found = False
        syscall_count = 0
        processed_blocks = 0
        
        for line_idx, line in enumerate(lines):
            line = line.strip()
            
            # 跳过空行和Summary行
            if not line or "Summary of events:" in line:
                continue
            
            # 检查是否是进程行
            process_match = re.search(process_pattern, line)
            if process_match:
                # 如果找到新的进程行，处理前一个进程的统计
                if current_process:
                    logging.info(f"进程 {current_process} 解析了 {syscall_count} 个系统调用")
                
                # 重置状态
                process_name, pid, events_count, percentage = process_match.groups()
                current_process = f"{process_name}_{pid}"
                processed_blocks += 1
                
                # 初始化进程数据
                results['processes'][current_process] = {
                    'name': process_name,
                    'pid': int(pid),
                    'events': int(events_count),
                    'percentage': float(percentage),
                    'syscalls': {}
                }
                
                # 重置系统调用解析状态
                in_syscall_table = False
                header_found = False
                syscall_count = 0
                continue
            
            # 检查是否是表头行
            if "syscall" in line and "calls" in line and "errors" in line and "total" in line:
                header_found = True
                continue
            
            # 跳过表头下面的单位行和分隔线
            if header_found and not in_syscall_table:
                if "msec" in line or "------" in line:
                    continue
                in_syscall_table = True
            
            # 解析系统调用行
            if in_syscall_table and current_process:
                # 输出调试信息
                logging.debug(f"尝试解析系统调用行: {line}")
                
                try:
                    # 使用更精确的方式提取系统调用信息
                    # 系统调用名称通常是左对齐的，其他数据是右对齐的
                    
                    # 检查行是否为空或只包含空格
                    if not line.strip():
                        continue
                        
                    # 检查是否是新的进程块开始
                    if re.search(process_pattern, line):
                        in_syscall_table = False
                        continue
                        
                    # 先提取系统调用名称（通常是行首的非空白字符串）
                    syscall_name_match = re.match(r'^\s*([a-zA-Z0-9_]+)', line)
                    if not syscall_name_match:
                        logging.debug(f"无法识别系统调用名称: {line}")
                        continue
                    
                    syscall = syscall_name_match.group(1)
                    
                    # 提取数字部分（使用正则表达式匹配所有数字）
                    numbers = re.findall(r'\s+(\d+(?:\.\d+)?)', line)
                    
                    # 检查是否有足够的数字
                    if len(numbers) < 7:
                        logging.debug(f"系统调用行数据不完整: {line}, 找到的数字: {numbers}")
                        continue
                    
                    # 解析数字
                    calls = int(float(numbers[0]))
                    errors = int(float(numbers[1]))
                    total_msec = float(numbers[2])
                    min_msec = float(numbers[3])
                    avg_msec = float(numbers[4])
                    max_msec = float(numbers[5])
                    
                    # 处理标准差（可能带有百分号）
                    stddev_str = numbers[6]
                    if '%' in line:
                        stddev_match = re.search(r'(\d+\.\d+)%', line)
                        if stddev_match:
                            stddev = float(stddev_match.group(1))
                        else:
                            stddev = float(stddev_str)
                    else:
                        stddev = float(stddev_str)
                    
                    # 增加系统调用计数
                    syscall_count += 1
                    
                    # 记录详细的调试信息
                    logging.debug(f"成功解析系统调用: {syscall}, 调用次数: {calls}, 错误次数: {errors}, "
                                 f"总时间: {total_msec}ms, 最小: {min_msec}ms, 平均: {avg_msec}ms, "
                                 f"最大: {max_msec}ms, 标准差: {stddev}%")
                    
                    # 更新进程的系统调用数据
                    results['processes'][current_process]['syscalls'][syscall] = {
                        'calls': calls,
                        'errors': errors,
                        'total_msec': total_msec,
                        'min_msec': min_msec,
                        'avg_msec': avg_msec,
                        'max_msec': max_msec,
                        'stddev_percent': stddev
                    }
                    
                    # 更新全局系统调用统计
                    if syscall not in results['syscalls']:
                        results['syscalls'][syscall] = {
                            'calls': 0,
                            'errors': 0,
                            'total_msec': 0.0
                        }
                    
                    results['syscalls'][syscall]['calls'] += calls
                    results['syscalls'][syscall]['errors'] += errors
                    results['syscalls'][syscall]['total_msec'] += total_msec
                    
                    # 更新全局总计
                    results['total_calls'] += calls
                    results['total_time'] += total_msec / 1000.0  # 转换为秒
                except (ValueError, IndexError) as e:
                    logging.debug(f"解析系统调用行失败: {line}, 错误: {e}")

        # 处理最后一个进程的统计
        if current_process:
            logging.info(f"进程 {current_process} 解析了 {syscall_count} 个系统调用")
        
        # 计算全局系统调用的平均时间
        for syscall in results['syscalls']:
            if results['syscalls'][syscall]['calls'] > 0:
                results['syscalls'][syscall]['avg_msec'] = (
                    results['syscalls'][syscall]['total_msec'] / 
                    results['syscalls'][syscall]['calls']
                )
        
        total_time = time.time() - start_time
        logging.info(f"系统调用摘要数据解析完成，耗时 {total_time:.2f} 秒")
        logging.info(f"共解析 {len(results['processes'])} 个进程块，处理了 {processed_blocks} 个有效块")
        logging.info(f"共解析 {len(results['syscalls'])} 种系统调用，总调用次数: {results['total_calls']}")
        
        # 检查是否有解析到系统调用
        if not results['syscalls']:
            logging.warning(f"未能从perf trace日志中解析出任何系统调用数据: {file_path}")
            # 尝试输出文件内容的前100个字符，帮助诊断问题
            if content:
                logging.warning(f"文件内容前100个字符: {content[:100]}")
                
                # 尝试查找表头，帮助诊断问题
                header_line_idx = None
                for i, line in enumerate(lines):
                    if "syscall" in line and "calls" in line and "errors" in line:
                        header_line_idx = i
                        logging.warning(f"找到表头行 {i+1}: {line}")
                        break
                
                if header_line_idx is not None:
                    # 输出接下来的几行，帮助诊断问题
                    for j in range(header_line_idx+1, min(header_line_idx+6, len(lines))):
                        logging.warning(f"表头后的行 {j+1}: {lines[j]}")
                
        return results

    except MemoryError:
        logging.error(f"解析 perf trace 日志文件时内存不足: {file_path}")
        # 返回空结果，避免程序崩溃
        return []
    except Exception as e:
        logging.error(f"解析 perf trace 日志文件时出错: {e}")
        import traceback
        logging.error(traceback.format_exc())
        return []


def execute_perf_report(perf_record_file, perf_report_path):
    """
    执行 perf report 命令并生成报告文件
    
    参数：
        perf_record_file: perf record 生成的数据文件
        perf_report_path: 输出的报告文件路径
    
    返回：
        bool: 执行是否成功
    """
    if not os.path.exists(perf_record_file):
        logging.error(f"perf record 文件不存在: {perf_record_file}")
        return False
    
    logging.info(f"生成 perf report: {perf_record_file} -> {perf_report_path}")
    
    # 生成 perf report 文本文件
    perf_report_command = [
        "sudo", "perf", "report", "-i", perf_record_file, "--stdio"
    ]
    
    try:
        with open(perf_report_path, "w") as report_file:
            process = subprocess.run(
                perf_report_command,
                stdout=report_file,
                stderr=subprocess.PIPE,
                text=True,
                check=False
            )
        
        if process.returncode != 0:
            logging.error(f"生成 perf report 失败: {process.stderr}")
            return False
        
        logging.info(f"成功生成 perf report: {perf_report_path}")
        return True
    except Exception as e:
        logging.error(f"执行 perf report 命令时出错: {e}")
        return False


def save_result(result_dict, result_dir, file_prefix):
    """
    保存单次测试结果到JSON文件
    
    参数：
        result_dict: 包含测试结果的字典
        result_dir: 结果存储目录
        file_prefix: 文件名前缀
    """
    os.makedirs(result_dir, exist_ok=True)
    result_file = os.path.join(result_dir, f"{file_prefix}.json")
    
    try:
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, ensure_ascii=False, indent=2)
        logging.info(f"已保存测试结果到 {result_file}")
        
        # 同时将结果添加到全局results列表，以便后续汇总
        global results
        if 'results' in globals() and isinstance(results, list):
            results.append(result_dict)
        else:
            logging.warning("全局results变量未初始化或不是列表，无法添加结果")
    except Exception as e:
        logging.error(f"保存结果文件时出错: {e}")


def run_test_case(init_sql, index_sql, result_dir, runs=3, enable_perf_record=False, enable_perf_stat=True, is_file=False, arch="x86"):
    """
    执行测试用例并收集性能数据
    
    参数：
        sql_init: 初始化SQL文件
        sql_file: 要执行的SQL文件
        result_dir: 结果存储目录
        runs: 测试运行次数，默认为3
        
    返回：
        bool: 测试是否成功完成
    """
    # 从result_dir路径中提取并发数（例如：路径中的 "index_build_concurrent_8" -> 8）
    try:
        concurrent = int(re.search(r'concurrent_(\d+)', result_dir).group(1))
    except (AttributeError, ValueError):
        logging.warning(f"无法从目录名 {result_dir} 解析并发数，使用默认值 1")
        concurrent = 1
    
    logging.info(f"开始运行测试用例: {os.path.basename(index_sql)}，计划运行 {runs} 次")
    
    # 确保存在全局results变量
    global results
    if 'results' not in globals() or not isinstance(results, list):
        results = []
    
    for index in range(runs):
        logging.info(f"执行第 {index+1}/{runs} 次测试: {os.path.basename(index_sql)}")
        
        # 初始化结果字典（即使后续出错也可以记录本轮情况）
        result_dict = {
            "concurrent": concurrent,
            "type": "none",  # 默认为none，后面根据实际情况更新
            "sql_file": index_sql if is_file else index_sql,  # 如果是文件则保存文件名，否则保存SQL内容
            "timestamp": datetime.now(shanghai_tz).isoformat(),
            "function_calls": None,
            "syscall_stats": None,
            "run_index": index,  # 添加运行索引
            "execution_time": 0  # 添加执行时间字段，默认为0
        }
        
        # 执行Perf测试
        init_success = execute_sql(init_sql, is_file=is_file)
        if not init_success:
            logging.error("初始化SQL执行失败，跳过本轮测试")
            # 记录失败结果，使用默认值占位，便于后续汇总
            result_dict.update({
                "type": "init_failed",
                "avg_total_cpu": 0,
                "avg_per_core": {},
                "mem_uss": 0,
                "mem_pss": 0,
                "mem_rss": 0,
                "monitored_cores_info": {},
                "perf_stat": {},
                "perf_stat_source": "init_failed"
            })
            save_result(result_dict, result_dir, f"result_{index}")
            continue
        
        perf_result = record_perf(index_sql, result_dir, 
                                   enable_perf_record=enable_perf_record, 
                                   enable_perf_stat=enable_perf_stat, 
                                   is_file=is_file)
        time.sleep(10)
        
        # 收集性能数据
        if perf_result:
            perf_stat_file, perf_record_file, time_window, execution_time = perf_result
            start, end = time_window
            
            # 更新执行时间
            result_dict["execution_time"] = execution_time
            
            # 收集CPU和内存性能数据
            try:
                total_cpu, per_core, mem_uss, mem_pss, mem_rss, monitored_cores_info = collect_performance_data(start, end)
                # 更新结果字典中的性能数据
                result_dict.update({
                    "avg_total_cpu": total_cpu,
                    "avg_per_core": per_core,
                    "mem_uss": mem_uss,
                    "mem_pss": mem_pss,
                    "mem_rss": mem_rss,
                    "monitored_cores_info": monitored_cores_info
                })
            except Exception as e:
                logging.error(f"收集性能数据时出错: {e}")
                # 使用默认值
                result_dict.update({
                    "avg_total_cpu": 0,
                    "avg_per_core": {},
                    "mem_uss": 0,
                    "mem_pss": 0,
                    "mem_rss": 0,
                    "monitored_cores_info": {}
                })
            
            # 解析 perf stat（如果文件存在）
            if perf_stat_file and os.path.exists(perf_stat_file):
                try:
                    # 首先检查是否存在合并文件
                    merged_file = perf_stat_file + ".merged"
                    if os.path.exists(merged_file):
                        logging.info(f"解析合并的perf stat文件: {merged_file}")
                        perf_stat_data = parse_merged_perf_stat(merged_file)
                        if perf_stat_data:
                            result_dict["perf_stat"] = perf_stat_data
                            result_dict["perf_stat_source"] = "merged"
                            logging.info(f"成功解析合并文件，包含 {perf_stat_data.get('file_count', 0)} 个子文件的数据")
                        else:
                            # 如果合并文件解析失败，回退到原始文件
                            logging.warning("合并文件解析失败，回退到原始文件")
                            perf_stat_data = parse_perf_stat(perf_stat_file)
                            result_dict["perf_stat"] = perf_stat_data
                            result_dict["perf_stat_source"] = "original"
                    else:
                        # 使用原始文件
                        logging.info(f"解析perf stat文件: {perf_stat_file}")
                        perf_stat_data = parse_perf_stat(perf_stat_file)
                        result_dict["perf_stat"] = perf_stat_data
                        result_dict["perf_stat_source"] = "original"
                    
                    # 更新type为stat
                    result_dict["type"] = "stat"
                    
                    # 如果启用了perf stat并有duration数据，使用它的结果
                    if "total_duration" in perf_stat_data:
                        # 使用合并后的总时间
                        result_dict["execution_time"] = perf_stat_data["total_duration"]
                    elif "duration" in perf_stat_data:
                        # 使用单个文件的duration
                        result_dict["execution_time"] = perf_stat_data["duration"]
                        
                except Exception as e:
                    logging.error(f"解析perf stat文件时出错: {e}")
                    result_dict["perf_stat"] = {}
                    result_dict["perf_stat_source"] = "error"
            else:
                logging.warning(f"perf stat文件不存在或无效: {perf_stat_file}")
                result_dict["perf_stat"] = {}
                result_dict["perf_stat_source"] = "missing"
            
            # 解析 perf record（如果文件存在）
            if perf_record_file and os.path.exists(perf_record_file):
                try:
                    logging.info(f"解析perf record文件: {perf_record_file}")
                    perf_report_path = str(perf_record_file).replace('.data', '.report')
                    execute_perf_report(perf_record_file, perf_report_path)
                    result_dict["function_calls"] = parse_perf_report(perf_report_path)
                    # 更新type为record（如果已经是stat，保持不变）
                    if result_dict["type"] != "stat":
                        result_dict["type"] = "record"
                except Exception as e:
                    logging.error(f"解析perf record文件时出错: {e}")
                    result_dict["function_calls"] = []
            else:
                logging.warning(f"perf record文件不存在或无效: {perf_record_file}")
                result_dict["function_calls"] = []
        else:
            logging.warning("没有获取到perf记录结果，使用默认值")
            # 没有perf结果，使用默认值
            result_dict.update({
                "avg_total_cpu": 0,
                "avg_per_core": {},
                "mem_uss": 0,
                "mem_pss": 0,
                "mem_rss": 0,
                "monitored_cores_info": {},
                "perf_stat": {}
            })
        
        # 保存结果到文件
        save_result(result_dict, result_dir, f"result_{index}")
        
        # 测试之间休息一下
        if index < runs - 1:
            logging.info(f"第 {index+1}/{runs} 次测试完成，休息 5 秒后继续下一次测试...")
            time.sleep(5)
    
    logging.info(f"完成全部 {runs} 次测试: {os.path.basename(index_sql)}")
    return True


def main(data_set, cgroup_name=CGROUP_NAME, pg_user=PG_USER, pg_port=PG_PORT, pg_directory=pg_dir,
         db_name=PG_DB,
         enable_perf_record=False, enable_perf_stat=True, enable_smem=True, enable_vmstat=False,
         concurrent=0, clusters=100, index_type="hnsw", runs=3, arch="x86", support_perf_stat_g=None):
    if data_set is None:
        print("请指定数据集")
        return
    
    # 更新全局变量
    global CGROUP_NAME, PG_USER, PG_PORT, PG_DB, pg_dir, SUPPORT_PERF_STAT_G
    global results_dir, current_time, log_file, mpstat_file, smem_file, vmstat_file, results
    
    # 保存当前索引类型供其他函数使用
    global global_index_type
    global_index_type = index_type
    
    # 清理数据集名称，去除可能的回车符和其他空白字符
    data_set = data_set.strip()
    
    # 设置全局变量
    CGROUP_NAME = cgroup_name
    PG_USER = pg_user
    PG_PORT = pg_port
    PG_DB = db_name
    pg_dir = pg_directory
    
    # 处理perf stat -G参数支持
    if support_perf_stat_g is None:
        # 如果未指定，自动检测
        SUPPORT_PERF_STAT_G = check_perf_stat_g_support()
        logging.info(f"自动检测perf stat -G支持结果: {SUPPORT_PERF_STAT_G}")
    else:
        # 使用用户指定的值
        SUPPORT_PERF_STAT_G = support_perf_stat_g
        logging.info(f"用户指定perf stat -G支持: {SUPPORT_PERF_STAT_G}")
    
    logging.info(f"使用配置: CGROUP_NAME={CGROUP_NAME}, PG_USER={PG_USER}, PG_PORT={PG_PORT}, PG_DB={PG_DB}, pg_dir={pg_dir}")
    logging.info(f"性能监控配置: perf_record={enable_perf_record}, perf_stat={enable_perf_stat}, smem={enable_smem}, vmstat={enable_vmstat}")
    logging.info(f"索引配置: 并发数={concurrent}, 簇数={clusters}, 索引类型={index_type}")
    logging.info(f"架构: {arch}")
    logging.info(f"perf stat -G参数支持: {SUPPORT_PERF_STAT_G}")
    
    # 如果不支持-G参数，记录当前cgroup中的进程信息
    if not SUPPORT_PERF_STAT_G:
        initial_pids = get_cgroup_pids(CGROUP_NAME)
        logging.info(f"当前cgroup {CGROUP_NAME} 中的进程PID: {initial_pids}")
    
    # 生成SQL内容（不生成文件）
    init_sql, index_sql = generate_sql_content(data_set, concurrent, clusters, index_type)
    
    # 更新clusters为实际使用值（对IVF-Flat索引使用推荐簇数）
    if index_type.lower() == 'ivfflat' and clusters == 100 and data_set in DATASET_CLUSTERS_MAPPING:
        clusters = DATASET_CLUSTERS_MAPPING[data_set]
    
    # 创建目录结构
    results_base = os.environ.get("END2END_RESULTS_DIR", basic_path)
    results_dir = os.path.join(results_base, f"results")
    arch_dir = os.path.join(results_dir, arch)
    data_results_dir = os.path.join(arch_dir, f"{data_set}_concurrent_{concurrent}_{index_type}")
    
    # 创建目录
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(arch_dir, exist_ok=True)
    os.makedirs(data_results_dir, exist_ok=True)
    
    current_time = datetime.now(shanghai_tz).strftime("%Y%m%d_%H%M")
    log_file = os.path.join(data_results_dir, "logfile.log")
    mpstat_file = os.path.join(arch_dir, f"mpstat_{current_time}.csv")
    smem_file = os.path.join(arch_dir, f"smem_{current_time}.csv")
    vmstat_file = os.path.join(arch_dir, f"vmstat_{current_time}.csv")
    
    # 创建结果目录
    result_dir = os.path.join(data_results_dir, f"run_{current_time}")
    os.makedirs(result_dir, exist_ok=True)
    
    # 创建一个统一的CSV结果文件
    csv_result_file = os.path.join(results_dir, "results_all.csv")
    # 检查文件是否存在来决定是否需要写入CSV头部
    csv_header_needed = not os.path.exists(csv_result_file)
    
    setup_logging()
    try:
        monitoring_threads = []
        if enable_smem or enable_vmstat:
            monitoring_threads = start_performance_monitoring(enable_smem=enable_smem, enable_vmstat=enable_vmstat)
            time.sleep(5)

        # 清空结果列表
        results = []
        
        # 运行测试
        run_test_case(init_sql, index_sql, result_dir, 
                      runs=runs,
                      enable_perf_record=enable_perf_record, 
                      enable_perf_stat=enable_perf_stat,
                      is_file=False,
                      arch=arch)
        
        # 保存结果到CSV文件
        if results:  # 确保有结果才保存
            # 展开并添加完整信息到结果中
            flattened_results = []
            for result in results:
                # 创建展开的结果字典
                flat_result = {}
                
                # 添加基本信息
                flat_result['arch'] = arch
                flat_result['dataset'] = data_set
                flat_result['table'] = DATASET_TABLE_MAPPING.get(data_set, "unknown")
                flat_result['index_type'] = index_type
                flat_result['clusters'] = clusters if index_type.lower() == 'ivfflat' else None
                flat_result['support_perf_stat_g'] = SUPPORT_PERF_STAT_G
                
                # 添加基本测试信息
                for key in ['concurrent', 'type', 'timestamp', 'run_index', 'execution_time', 'perf_stat_source']:
                    if key in result:
                        flat_result[key] = result[key]
                
                # 展开CPU数据
                if 'avg_total_cpu' in result and result['avg_total_cpu']:
                    cpu_data = result['avg_total_cpu']
                    if isinstance(cpu_data, dict):
                        flat_result['cpu_usr_pct'] = cpu_data.get('%usr', 0)
                        flat_result['cpu_sys_pct'] = cpu_data.get('%sys', 0) 
                        flat_result['cpu_total_pct'] = cpu_data.get('%total', 0)
                
                # 展开内存数据
                flat_result['mem_uss_mb'] = result.get('mem_uss', 0)
                flat_result['mem_pss_mb'] = result.get('mem_pss', 0)
                flat_result['mem_rss_mb'] = result.get('mem_rss', 0)
                
                # 展开监控核心信息
                if 'monitored_cores_info' in result and result['monitored_cores_info']:
                    cores_info = result['monitored_cores_info']
                    if isinstance(cores_info, dict):
                        flat_result['monitored_cpuset'] = cores_info.get('cpuset', '')
                        flat_result['monitored_cores_count'] = cores_info.get('monitored_cores', 0)
                
                # 展开perf stat数据
                if 'perf_stat' in result and result['perf_stat']:
                    perf_data = result['perf_stat']
                    if isinstance(perf_data, dict):
                        # 主要性能计数器（匹配实际JSON字段名）
                        metric_mappings = {
                            'cycles': 'perf_cycles',
                            'instructions': 'perf_instructions', 
                            'msec': 'perf_cpu_clock_msec',
                            'seconds': 'perf_seconds',
                            'duration': 'perf_duration',
                            'L1-dcache-load-misses': 'perf_l1_dcache_load_misses',
                            'L1-dcache-loads': 'perf_l1_dcache_loads',
                            'cache-misses': 'perf_cache_misses',
                            'cache-references': 'perf_cache_references'
                        }
                        
                        for metric, csv_field in metric_mappings.items():
                            if metric in perf_data:
                                # 处理可能的字符串格式大数值
                                value = perf_data[metric]
                                if isinstance(value, str):
                                    try:
                                        value = float(value)
                                    except ValueError:
                                        value = 0
                                flat_result[csv_field] = value
                        
                        # 计算指标
                        flat_result['perf_ipc'] = perf_data.get('ipc', 0)
                        flat_result['perf_cache_miss_rate'] = perf_data.get('cache_miss_rate_percent', 0)
                        flat_result['perf_total_duration'] = perf_data.get('total_duration', 0)
                        flat_result['perf_file_count'] = perf_data.get('file_count', 0)
                
                # 添加函数调用统计（如果有perf record数据）
                if 'function_calls' in result and result['function_calls'] and len(result['function_calls']) > 0:
                    # 取前5个最耗时的函数
                    top_functions = result['function_calls'][:10]
                    for i, func in enumerate(top_functions):
                        if isinstance(func, dict):
                            flat_result[f'top_func_{i+1}_overhead'] = func.get('Overhead', 0)
                            flat_result[f'top_func_{i+1}_symbol'] = func.get('Symbol', '')
                
                flattened_results.append(flat_result)
            
            logging.info(f"保存测试结果到 {csv_result_file}")
            df = pd.DataFrame(flattened_results)
            
            # 统一CSV表头：如文件已存在则读入并合并列集，重写文件，确保列一致
            if os.path.exists(csv_result_file):
                try:
                    existing_df = pd.read_csv(csv_result_file)
                except Exception as e:
                    logging.warning(f"读取已存在的结果文件失败，将直接重写: {e}")
                    existing_df = pd.DataFrame()
                
                if not existing_df.empty:
                    all_cols = sorted(set(existing_df.columns) | set(df.columns))
                    existing_df = existing_df.reindex(columns=all_cols)
                    df = df.reindex(columns=all_cols)
                    combined_df = pd.concat([existing_df, df], ignore_index=True)
                    combined_df.to_csv(csv_result_file, index=False)
                    logging.info(f"已合并并重写CSV，共 {len(combined_df)} 条，列数 {len(all_cols)}")
                else:
                    df.to_csv(csv_result_file, index=False)
                    logging.info(f"已保存 {len(flattened_results)} 条测试结果（文件此前为空/不可读），列数 {len(df.columns)}")
            else:
                df.to_csv(csv_result_file, index=False)
                logging.info(f"已创建新CSV并保存 {len(flattened_results)} 条测试结果，列数 {len(df.columns)}")
        else:
            logging.warning(f"测试没有产生任何结果")

    finally:
        if monitoring_threads:
            stop_performance_monitoring(monitoring_threads)
        logging.info(f"所有测试结果已保存到 {csv_result_file}")

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="PostgreSQL索引构建性能测试工具")
    
    # 必选参数
    parser.add_argument("data_set", help=f"数据集名称，支持：{', '.join(DATASET_TABLE_MAPPING.keys())}")
    
    # PostgreSQL配置参数
    parser.add_argument("--cgroup_name", default="pg_limits", help="cgroup名称，默认为pg_limits")
    parser.add_argument("--pg_user", default="qtt", help="PostgreSQL用户名，默认为qtt")
    parser.add_argument("--pg_port", default="5433", help="PostgreSQL端口，默认为5433")
    parser.add_argument("--pg_dir", default="/home/qtt/worksapces/pg/pgBuild_ch3/", help="PostgreSQL安装目录")
    parser.add_argument("--db_name", default="lab3", help="数据库名，默认为lab3")
    
    # 索引建立参数
    parser.add_argument("--concurrent", type=int, default=0, help="索引构建并发数，默认为0")
    parser.add_argument("--clusters", type=int, default=100, help="IVF-Flat索引簇数，默认会根据数据集选择推荐簇数")
    parser.add_argument("--index_type", choices=["hnsw", "ivfflat"], default="hnsw", help="索引类型，默认为hnsw")
    parser.add_argument("--runs", type=int, default=3, help="每个测试运行次数，默认为3")
    
    # 架构参数
    parser.add_argument("--arch", choices=["x86", "arm", "riscv"], default="x86", help="CPU架构，默认为x86")
    
    # 性能监控选项
    parser.add_argument("--perf_record", action="store_true", help="启用perf record记录")
    parser.add_argument("--perf_stat", action="store_true", help="启用perf stat记录")
    parser.add_argument("--smem", action="store_true", help="启用smem内存监控")
    parser.add_argument("--vmstat", action="store_true", help="启用vmstat监控")
    
    # 新增：perf stat -G参数支持选项
    perf_g_group = parser.add_mutually_exclusive_group()
    perf_g_group.add_argument("--support_perf_stat_g", action="store_true", 
                             help="强制启用perf stat -G参数（适用于支持该参数的系统）")
    perf_g_group.add_argument("--no_support_perf_stat_g", action="store_true",
                             help="强制禁用perf stat -G参数，使用进程PID监控模式")
    
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    # 处理perf stat -G参数支持选项
    support_perf_stat_g = None
    if args.support_perf_stat_g:
        support_perf_stat_g = True
    elif args.no_support_perf_stat_g:
        support_perf_stat_g = False
    # 如果都没有指定，support_perf_stat_g保持None，main函数会自动检测
    
    main(
        data_set=args.data_set,
        cgroup_name=args.cgroup_name,
        pg_user=args.pg_user,
        pg_port=args.pg_port,
        pg_directory=args.pg_dir,
        db_name=args.db_name,
        enable_perf_record=args.perf_record,
        enable_perf_stat=args.perf_stat,
        enable_smem=args.smem,
        enable_vmstat=args.vmstat,
        concurrent=args.concurrent,
        clusters=args.clusters,
        index_type=args.index_type,
        runs=args.runs,
        arch=args.arch,
        support_perf_stat_g=support_perf_stat_g
    )
