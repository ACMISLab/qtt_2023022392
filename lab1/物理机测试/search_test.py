from dataclasses import dataclass
from typing import List, Dict, Optional, Generator, Tuple
import os
from pathlib import Path
import logging
import signal
import threading
from contextlib import contextmanager
import psycopg2
from psycopg2.pool import SimpleConnectionPool
import pytz
from datetime import datetime
import time
import subprocess
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import re
from collections import defaultdict
import numpy as np
import queue  # 导入 queue 模块以解决未解析的引用
import traceback  # 导入 traceback 模块以打印详细错误信息
import concurrent.futures  # 导入 concurrent.futures 模块以实现超时功能
import argparse  # 导入参数解析模块
import uuid

# 导入数据集与表名映射关系
from sql_templates import (
    DATASET_TABLE_MAPPING,
    DATASET_CLUSTERS_MAPPING,
    HNSW_INDEX_CREATE_TEMPLATE,
    IVFFLAT_INDEX_CREATE_TEMPLATE,
    INIT_SQL_TEMPLATE,
    HNSW_EF_CONSTRUCTION,
    HNSW_EF_SEARCH,
    IVFFLAT_DEFAULT_PROBES,
)

# Set Shanghai timezone
shanghai_tz = pytz.timezone("Asia/Shanghai")

################ 全局变量 ##################
# 设置cgroup名称为全局变量（默认值，可通过命令行参数覆盖）
cgroup_name = "pg_limits"
# 设置PostgreSQL用户名为全局变量（默认值，可通过命令行参数覆盖）
PG_USER = "qtt"
PG_PORT = "5433"
PG_DIR = "/home/qtt/worksapces/pg/pgBuild_ch3/"
# 性能监控选项默认值
ENABLE_MPSTAT = True
ENABLE_SMEM = True
ENABLE_PERF_RECORD = False
ENABLE_PERF_STAT = True
# 新增默认值
EXECUTION_TIME = 130  # 默认运行时间（秒）
ARCH = "riscv"  # 默认架构名，可选值："x86", "arm", "riscv"
DATASET = "NYTimes"  # 默认数据集名称
TOP_K = 100
# 新增：是否支持perf stat -G参数，默认为True
SUPPORT_PERF_STAT_G = True

################ Utility Commands ##################
# 添加 perf stat 事件列表
perf_events = [
    "task-clock", "cycles", "instructions", "cache-misses",
    "cache-references", "L1-dcache-load-misses", "L1-dcache-loads"
]

# 获取cgroup的cpuset.cpus值
def get_cgroup_cpuset(cgroup_name_param=None):
    """获取指定cgroup的cpuset.cpus值"""
    global cgroup_name
    # 如果没有提供参数，使用全局变量
    if cgroup_name_param is None:
        cgroup_name_param = cgroup_name

    cgroup_path = "/sys/fs/cgroup"
    cpuset_file = f"{cgroup_path}/{cgroup_name_param}/cpuset.cpus"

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

# 获取cgroup中当前所有进程的PID列表
def get_cgroup_pids(cgroup_name_param=None):
    """获取指定cgroup中的所有进程PID"""
    global cgroup_name

    if cgroup_name_param is None:
        cgroup_name_param = cgroup_name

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
                # 更详细的日志信息
                current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                logging.info(f"[{current_time}] 从{procs_file}读取到{len(valid_pids)}个进程PID")
                logging.info(f"[{current_time}] PID详细列表: {sorted(valid_pids)}")

                # 额外验证：检查这些PID是否实际存在并属于PostgreSQL
                pg_pids = []
                other_pids = []
                for pid in valid_pids:
                    try:
                        # 读取进程命令行，确认是否为PostgreSQL相关
                        cmdline_file = f"/proc/{pid}/cmdline"
                        if os.path.exists(cmdline_file):
                            with open(cmdline_file, 'r') as cmd_f:
                                cmdline = cmd_f.read().replace('\x00', ' ').strip()
                                if 'postgres' in cmdline.lower():
                                    pg_pids.append(pid)
                                else:
                                    other_pids.append(pid)
                    except:
                        # 进程可能已经退出，忽略错误
                        pass

                if pg_pids:
                    logging.info(f"[{current_time}] PostgreSQL相关进程 ({len(pg_pids)}个): {sorted(pg_pids)}")
                if other_pids:
                    logging.info(f"[{current_time}] 其他进程 ({len(other_pids)}个): {sorted(other_pids)}")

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
    """构建perf stat命令，根据系统支持情况选择不同的参数"""
    global SUPPORT_PERF_STAT_G, cgroup_name

    if cgroup_name_param is None:
        cgroup_name_param = cgroup_name
    if support_g is None:
        support_g = SUPPORT_PERF_STAT_G

    base_cmd = ["sudo", "perf", "stat", "-a", "-e", events_str, "-o", str(output_file)]

    if support_g:
        # 如果支持-G参数，优先使用--cgroup格式（较新的perf版本）
        # 如果失败，回退到-G格式（较老的perf版本）
        cmd = base_cmd + ["--cgroup", cgroup_name_param]
        logging.info(f"使用cgroup监控模式: --cgroup {cgroup_name_param}")
    else:
        # 如果不支持-G参数，使用进程PID监控
        pids = get_cgroup_pids(cgroup_name_param)
        if pids:
            # 使用逗号分隔的PID列表
            pid_list = ",".join(pids)
            cmd = base_cmd + ["-p", pid_list]
            logging.info(f"使用进程PID监控模式: -p {pid_list}")
        else:
            # 如果没有找到进程，回退到基本监控模式
            cmd = base_cmd
            logging.warning("未找到cgroup中的进程，使用全局监控模式")

    return cmd

def build_adaptive_perf_stat_command(events_str, output_file, cgroup_name_param=None, support_g=None):
    """
    构建自适应的perf stat命令，支持动态PID监控

    返回：
        (command, use_pid_mode): 命令列表和是否使用PID模式的标志
    """
    global SUPPORT_PERF_STAT_G, cgroup_name

    if cgroup_name_param is None:
        cgroup_name_param = cgroup_name
    if support_g is None:
        support_g = SUPPORT_PERF_STAT_G

    if support_g:
        # 如果支持-G参数，使用cgroup监控（最佳方案）
        base_cmd = ["sudo", "perf", "stat", "-a", "-e", events_str, "-o", str(output_file)]
        cmd = base_cmd + ["--cgroup", cgroup_name_param]
        logging.info(f"使用cgroup监控模式: --cgroup {cgroup_name_param}")
        return cmd, False
    else:
        # 如果不支持-G参数，使用进程PID监控（需要动态更新）
        pids = get_cgroup_pids(cgroup_name_param)
        if pids:
            pid_list = ",".join(pids)
            # 注意：使用-p参数时不能同时使用-a参数
            base_cmd = ["sudo", "perf", "stat", "-e", events_str, "-o", str(output_file)]
            cmd = base_cmd + ["-p", pid_list]
            logging.info(f"使用进程PID监控模式: -p {pid_list}")
            return cmd, True
        else:
            # 如果没有找到进程，回退到全局监控模式
            base_cmd = ["sudo", "perf", "stat", "-a", "-e", events_str, "-o", str(output_file)]
            cmd = base_cmd
            logging.warning("未找到cgroup中的进程，使用全局监控模式")
            return cmd, False


def monitor_cgroup_pids(cgroup_name_param=None, check_interval=1.0):
    """动态监控cgroup中的进程变化，返回最新的PID列表"""
    if cgroup_name_param is None:
        cgroup_name_param = cgroup_name

    initial_pids = set(get_cgroup_pids(cgroup_name_param))
    current_pids = initial_pids.copy()

    logging.info(f"开始监控cgroup {cgroup_name_param} 中的进程变化（查询测试模式）")
    logging.info(f"初始进程PID: {sorted(initial_pids)}")

    while True:
        time.sleep(check_interval)
        new_pids = set(get_cgroup_pids(cgroup_name_param))

        if new_pids != current_pids:
            added_pids = new_pids - current_pids
            removed_pids = current_pids - new_pids

            if added_pids:
                logging.info(f"查询测试新增进程PID: {sorted(added_pids)}")
            if removed_pids:
                logging.info(f"查询测试移除进程PID: {sorted(removed_pids)}")

            current_pids = new_pids
            logging.info(f"查询测试当前活跃进程PID: {sorted(current_pids)}")

        yield sorted(current_pids)


class DynamicPerfStatMonitor:
    """动态perf stat监控器，支持进程PID变化时自动重启perf stat（for search_test.py）"""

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

        # 新增：预启动监控池（查询测试版本）
        self.pre_started_processes = []  # 预启动的perf进程池
        self.max_pre_start = 2  # 查询测试较少新进程，预启动2个即可
        self.pending_pids = []  # 等待监控的PID队列
        self._last_quick_warn = 0.0  # 限频“快速监控失败”告警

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
            logging.info("初始化查询测试动态PID监控模式")

            # 先启动预启动池
            self._prepare_pre_started_pool()

            # 先启动监控线程，再检查进程
            self.monitoring_thread = threading.Thread(target=self._monitor_pid_changes)
            self.monitoring_thread.daemon = True
            self.monitoring_thread.start()
            logging.info("查询测试动态监控线程已启动")

            # 获取当前PID并启动初始监控
            self.current_pids = set(get_cgroup_pids(self.cgroup_name_param))

            # 启动初始的perf stat进程
            if self.current_pids:
                initial_proc = self._start_perf_for_pids(self.current_pids)
                if initial_proc:
                    self.perf_processes.append(initial_proc)
                    logging.info(f"为查询测试初始进程启动perf stat监控，PID: {initial_proc.pid}")
            else:
                logging.warning("查询测试未找到初始进程，将等待新进程出现")

            return self.perf_processes[0] if self.perf_processes else self

    def _get_output_file(self):
        """获取输出文件名（支持多个输出文件）"""
        if self.output_counter == 0:
            return str(self.output_file)
        else:
            base = str(self.output_file)
            if '.' in base:
                name, ext = base.rsplit('.', 1)
                return f"{name}_{self.output_counter}.{ext}"
            else:
                return f"{base}_{self.output_counter}"

    def _start_perf_for_pids(self, pids):
        """为指定的PID列表启动perf stat"""
        if not pids:
            return None

        pid_list = ",".join(str(pid) for pid in sorted(pids))
        cmd = ["sudo", "perf", "stat", "-e", self.events_str,
               "-o", self._get_output_file(), "-p", pid_list]

        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            logging.info(f"为查询测试PID {pid_list} 启动perf stat监控，进程PID: {proc.pid}")
            self.output_counter += 1
            return proc
        except Exception as e:
            logging.error(f"启动查询测试perf stat失败: {e}")
            return None

    def _monitor_pid_changes(self):
        """监控PID变化并动态调整perf stat进程"""
        logging.info("开始动态PID监控线程（查询测试模式）")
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
                        # 二次确认，避免短命进程导致误报
                        time.sleep(0.2)
                        rechecked = set(get_cgroup_pids(self.cgroup_name_param))
                        stable_added = added_pids & rechecked
                        if not stable_added:
                            logging.debug(f"新增PID已在确认阶段消失，跳过快速监控: {sorted(added_pids)}")
                        else:
                            logging.info(f"查询测试中检测到新进程(稳定): {sorted(stable_added)}")
                            # 使用快速监控机制
                            new_proc = self._quickly_monitor_new_pids(stable_added)
                            if new_proc:
                                logging.info(f"已快速启动查询测试新进程监控")
                            else:
                                now_ts = time.time()
                                if now_ts - getattr(self, '_last_quick_warn', 0.0) > 5.0:
                                    logging.warning(f"快速监控查询测试新进程失败")
                                    self._last_quick_warn = now_ts
                                else:
                                    logging.debug(f"快速监控查询测试新进程失败（抑制重复告警）")

                    if removed_pids:
                        logging.info(f"查询测试中检测到进程退出: {sorted(removed_pids)}")
                        # 注意：已经启动的perf进程会继续运行直到停止

                    self.current_pids = new_pids

            except Exception as e:
                logging.error(f"查询测试PID监控线程出错: {e}")

        logging.info("查询测试PID监控线程结束")

    def stop_monitoring(self):
        """停止所有监控"""
        logging.info("停止动态perf stat监控（查询测试模式）")

        # 停止监控线程
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            self.stop_event.set()
            self.monitoring_thread.join(timeout=5)

        # 停止所有perf进程
        for i, proc in enumerate(self.perf_processes):
            if proc and proc.poll() is None:
                try:
                    logging.info(f"停止查询测试perf stat进程 {i+1}/{len(self.perf_processes)} (PID: {proc.pid})")
                    terminate_perf_process(proc.pid, 'stat')
                except Exception as e:
                    logging.error(f"停止查询测试perf进程时出错: {e}")

        # 清理预启动进程池
        for proc_info in self.pre_started_processes:
            try:
                proc = proc_info['process']
                if proc and proc.poll() is None:
                    proc.terminate()
                    logging.info(f"清理查询测试预启动进程: PID {proc.pid}")

                # 清理占位文件
                placeholder_file = proc_info['placeholder_file']
                if os.path.exists(placeholder_file):
                    os.remove(placeholder_file)
            except Exception as e:
                logging.error(f"清理查询测试预启动进程时出错: {e}")

        # 合并所有输出文件
        self._merge_output_files()

    def _merge_output_files(self):
        """合并多个perf stat输出文件"""
        if self.output_counter <= 1:
            return  # 只有一个文件，无需合并

        try:
            logging.info(f"合并查询测试的 {self.output_counter} 个perf stat输出文件")

            # 收集所有输出文件
            output_files = [str(self.output_file)]
            base_file = str(self.output_file)

            for i in range(1, self.output_counter):
                if '.' in base_file:
                    name, ext = base_file.rsplit('.', 1)
                    next_file = f"{name}_{i}.{ext}"
                else:
                    next_file = f"{base_file}_{i}"
                output_files.append(next_file)

            # 创建合并后的文件
            merged_file = str(self.output_file) + ".merged"

            with open(merged_file, 'w') as merged:
                merged.write("# 合并的查询测试perf stat输出文件\n")
                merged.write(f"# 包含 {len(output_files)} 个文件的数据\n\n")

                for i, file_path in enumerate(output_files):
                    if os.path.exists(file_path):
                        merged.write(f"# === 查询测试文件 {i+1}: {os.path.basename(file_path)} ===\n")
                        with open(file_path, 'r') as f:
                            merged.write(f.read())
                        merged.write(f"\n# === 查询测试文件 {i+1} 结束 ===\n\n")

            logging.info(f"已合并查询测试输出到: {merged_file}")

        except Exception as e:
            logging.error(f"合并查询测试输出文件时出错: {e}")

    def _prepare_pre_started_pool(self):
        """预启动一些perf stat进程，以便快速响应新进程（查询测试版本）"""
        logging.info(f"预启动 {self.max_pre_start} 个查询测试perf stat进程池")

        for i in range(self.max_pre_start):
            # 创建一个占位进程（监控系统进程1，基本无负载）
            placeholder_cmd = ["sudo", "perf", "stat", "-e", self.events_str,
                             "-o", f"/tmp/perf_search_placeholder_{i}_{os.getpid()}.txt", "-p", "1"]

            try:
                proc = subprocess.Popen(placeholder_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                self.pre_started_processes.append({
                    'process': proc,
                    'index': i,
                    'in_use': False,
                    'placeholder_file': f"/tmp/perf_search_placeholder_{i}_{os.getpid()}.txt"
                })
                logging.info(f"预启动查询测试perf进程 {i}: PID {proc.pid}")
                time.sleep(0.1)  # 短暂间隔避免同时启动过多进程
            except Exception as e:
                logging.error(f"预启动查询测试perf进程 {i} 失败: {e}")

        logging.info(f"成功预启动 {len(self.pre_started_processes)} 个查询测试perf进程")

    def _get_available_pre_started_process(self):
        """获取一个可用的预启动进程（查询测试版本）"""
        for proc_info in self.pre_started_processes:
            if not proc_info['in_use'] and proc_info['process'].poll() is None:
                proc_info['in_use'] = True
                return proc_info
        return None

    def _quickly_monitor_new_pids(self, new_pids):
        """快速监控新进程，优先使用预启动的进程（查询测试版本）"""
        if not new_pids:
            return

        logging.info(f"快速监控查询测试新进程: {sorted(new_pids)}")

        # 短暂延迟+二次校验，过滤短命/非postgres进程
        time.sleep(0.1)
        current_after_delay = set(get_cgroup_pids(self.cgroup_name_param))
        valid_pids = []
        skipped_missing = []
        skipped_non_pg = []
        for pid in new_pids:
            try:
                pid_str = str(pid)
                if pid_str not in current_after_delay or not os.path.exists(f"/proc/{pid_str}"):
                    skipped_missing.append(pid_str)
                    continue
                cmdline_file = f"/proc/{pid_str}/cmdline"
                is_pg = True
                if os.path.exists(cmdline_file):
                    with open(cmdline_file, 'r') as cmd_f:
                        cmdline = cmd_f.read().replace('\x00', ' ').lower()
                        is_pg = ('postgres' in cmdline)
                if not is_pg:
                    skipped_non_pg.append(pid_str)
                    continue
                valid_pids.append(pid_str)
            except Exception as e:
                logging.debug(f"检查查询测试进程 {pid} 时出错: {e}")

        if skipped_missing:
            logging.debug(f"以下新增PID在确认阶段消失或不可用: {skipped_missing}")
        if skipped_non_pg:
            logging.debug(f"以下新增PID非PostgreSQL相关，已忽略: {skipped_non_pg}")

        if not valid_pids:
            logging.debug("所有稳定的新进程均不可用或与PostgreSQL无关，跳过启动监控")
            return None

        # 尝试使用预启动的进程
        available_proc = self._get_available_pre_started_process()
        if available_proc:
            try:
                # 停止占位进程
                old_proc = available_proc['process']
                if old_proc.poll() is None:
                    old_proc.terminate()
                    time.sleep(0.1)

                # 立即启动新的监控
                pid_list = ",".join(str(pid) for pid in sorted(valid_pids))
                new_cmd = ["sudo", "perf", "stat", "-e", self.events_str,
                          "-o", self._get_output_file(), "-p", pid_list]

                new_proc = subprocess.Popen(new_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                available_proc['process'] = new_proc

                self.perf_processes.append(new_proc)
                # 重要：每启动一个新的perf stat输出文件，需要递增计数器，供后续合并使用
                self.output_counter += 1
                self.output_counter += 1

                logging.info(f"快速启动查询测试监控 PID {sorted(valid_pids)}，perf进程: {new_proc.pid}")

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
                logging.error(f"快速查询测试监控失败，回退到常规方式: {e}")
                available_proc['in_use'] = False

        # 回退到常规方式
        if valid_pids:
            return self._start_perf_for_pids(valid_pids)
        return None

    def _replenish_pre_started_pool(self):
        """补充预启动进程池（查询测试版本）"""
        try:
            # 检查当前可用的预启动进程数量
            available_count = sum(1 for proc_info in self.pre_started_processes
                                if not proc_info['in_use'] and proc_info['process'].poll() is None)

            need_count = self.max_pre_start - available_count
            if need_count <= 0:
                return

            logging.info(f"补充查询测试预启动池，需要添加 {need_count} 个进程")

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
                placeholder_cmd = ["sudo", "perf", "stat", "-e", self.events_str,
                                 "-o", f"/tmp/perf_search_placeholder_{slot_index}_{os.getpid()}.txt", "-p", "1"]

                try:
                    proc = subprocess.Popen(placeholder_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

                    if reuse_index is not None:
                        # 更新现有槽位
                        self.pre_started_processes[reuse_index].update({
                            'process': proc,
                            'in_use': False,
                            'placeholder_file': f"/tmp/perf_search_placeholder_{slot_index}_{os.getpid()}.txt"
                        })
                    else:
                        # 添加新槽位
                        self.pre_started_processes.append({
                            'process': proc,
                            'index': slot_index,
                            'in_use': False,
                            'placeholder_file': f"/tmp/perf_search_placeholder_{slot_index}_{os.getpid()}.txt"
                        })

                    logging.info(f"补充查询测试预启动进程 {slot_index}: PID {proc.pid}")
                    time.sleep(0.05)  # 短暂间隔
                except Exception as e:
                    logging.error(f"补充查询测试预启动进程 {slot_index} 失败: {e}")

        except Exception as e:
            logging.error(f"补充查询测试预启动池时出错: {e}")


# Configuration Class
@dataclass
class Config:
    result_dir: Path
    pg_dirs: Path
    query_dir: Path
    concurrency_levels: List[int]
    num_runs: int
    index_types: List[str]
    db_config: Dict[str, str]
    fixed_execution_time: int = 100  # 固定执行时间，默认为100秒
    total_runs: int = 0  # 添加total_runs字段，用于存储总运行次数
    enable_perf_stat: bool = True  # 是否启用 perf stat 记录
    enable_perf_record: bool = False  # 是否启用 perf record 记录
    enable_smem: bool = True  # 是否启用 smem 监控
    enable_mpstat: bool = True  # 是否启用 mpstat 监控
    arch: str = "riscv"  # 架构名，默认为 x86
    dataset: str = "NYTimes"  # 数据集名称
    top_k: int = 100

    @classmethod
    def load_default(cls, cgroup_name_param=None, pg_user=None, pg_port=None,
                     pg_dir=None, enable_smem=None, enable_mpstat=None,
                     enable_perf_record=None, enable_perf_stat=None,
                     concurrency_levels=None, index_types=None, num_runs=None,
                     execution_time=None, arch=None, dataset=None, result_dir=None,
                     db_name=None,
                     top_k=None,
                     support_perf_stat_g=None) -> 'Config':
        # 使用参数值，如果未提供则使用全局默认值
        global cgroup_name, PG_USER, PG_PORT, PG_DIR, ENABLE_SMEM, ENABLE_MPSTAT, ENABLE_PERF_RECORD, ENABLE_PERF_STAT, EXECUTION_TIME, ARCH, DATASET, TOP_K, SUPPORT_PERF_STAT_G

        _cgroup_name = cgroup_name_param if cgroup_name_param is not None else cgroup_name
        _pg_user = pg_user if pg_user is not None else PG_USER
        _pg_port = pg_port if pg_port is not None else PG_PORT
        _pg_dir = pg_dir if pg_dir is not None else PG_DIR

        # 处理perf stat -G参数支持
        if support_perf_stat_g is None:
            # 如果未指定，自动检测
            SUPPORT_PERF_STAT_G = check_perf_stat_g_support()
            logging.info(f"自动检测perf stat -G支持结果: {SUPPORT_PERF_STAT_G}")
        else:
            # 使用用户指定的值
            SUPPORT_PERF_STAT_G = support_perf_stat_g
            logging.info(f"用户指定perf stat -G支持: {SUPPORT_PERF_STAT_G}")

        # 调试日志 - 输出参数接收情况
        print(f"[调试信息] 接收到的参数: pg_user={pg_user}, PG_USER全局变量={PG_USER}")
        print(f"[调试信息] 使用的参数: _pg_user={_pg_user}")
        _enable_smem = enable_smem if enable_smem is not None else ENABLE_SMEM
        _enable_mpstat = enable_mpstat if enable_mpstat is not None else ENABLE_MPSTAT
        _enable_perf_record = enable_perf_record if enable_perf_record is not None else ENABLE_PERF_RECORD
        _enable_perf_stat = enable_perf_stat if enable_perf_stat is not None else ENABLE_PERF_STAT

        current_dir = Path(os.getcwd())

        # 默认并发度和索引类型配置
        default_concurrency_levels = [1, 2]
        default_index_types = ["ivfflat"]
        default_num_runs = 1

        # 如果提供了并发数参数，就使用提供的值
        _concurrency_levels = concurrency_levels if concurrency_levels is not None else default_concurrency_levels
        _index_types = index_types if index_types is not None else default_index_types
        _num_runs = num_runs if num_runs is not None else default_num_runs

        # 新增参数处理
        _execution_time = execution_time if execution_time is not None else EXECUTION_TIME
        _arch = arch if arch is not None else ARCH
        _dataset = dataset if dataset is not None else DATASET
        _db_name = db_name if db_name is not None else "lab3"
        _top_k = top_k if top_k is not None else TOP_K
        if _top_k <= 0:
            raise ValueError(f"top_k must be positive, got {_top_k}")

        # 如果不支持-G参数，记录当前cgroup中的进程信息
        if not SUPPORT_PERF_STAT_G:
            initial_pids = get_cgroup_pids(_cgroup_name)
            logging.info(f"当前cgroup {_cgroup_name} 中的进程PID: {initial_pids}")

        # 处理结果目录参数
        if result_dir is not None:
            # 使用用户提供的结果目录
            _result_dir = Path(result_dir)
            logging.info(f"使用自定义结果目录: {_result_dir}")
        else:
            # 使用默认结果目录
            _result_dir = current_dir / "results" / "search"
            logging.info(f"使用默认结果目录: {_result_dir}")

        db_config = {
            "host": "127.0.0.1",
            "port": _pg_port,
            "user": _pg_user,
            "dbname": _db_name
        }
        pg_password = os.environ.get("PGPASSWORD")
        if pg_password:
            db_config["password"] = pg_password

        config = cls(
            result_dir=_result_dir,  # 使用处理后的结果目录路径
            pg_dirs=Path(_pg_dir),
            query_dir=current_dir / "sql",
            concurrency_levels=_concurrency_levels,
            num_runs=_num_runs,
            index_types=_index_types,
            db_config=db_config,
            fixed_execution_time=_execution_time,  # 使用提供的执行时间
            enable_perf_stat=_enable_perf_stat,
            enable_perf_record=_enable_perf_record,
            enable_smem=_enable_smem,
            enable_mpstat=_enable_mpstat,
            arch=_arch,
            dataset=_dataset,
            top_k=_top_k
        )
        # 设置总运行次数等于用户指定的运行次数
        config.total_runs = config.num_runs
        return config


# Database Management Class
class DatabaseManager:
    def __init__(self, config: Config):
        self.config = config
        self.pool = SimpleConnectionPool(1, 16, **config.db_config)  # Increased max connections

    @contextmanager
    def get_connection(self) -> Generator:
        conn = self.pool.getconn()
        try:
            yield conn
        finally:
            self.pool.putconn(conn)


        def _list_table_indexes(self, cursor, table_name: str):
            """Return list of (schemaname, indexname) for a given table."""
            try:
                cursor.execute(
                    """
                    SELECT schemaname, indexname
                    FROM pg_indexes
                    WHERE tablename = %s
                    ORDER BY schemaname, indexname
                    """,
                    (table_name,)
                )
                rows = cursor.fetchall() or []
                logging.info(f"当前表 {table_name} 的索引: {[f'{r[0]}.{r[1]}' for r in rows]}")
                return rows
            except Exception as e:
                logging.error(f"列出表 {table_name} 索引失败: {e}")
                return []

    def create_index(self, index_type: str) -> None:
        """Create the specified index if it does not exist and drop other indexes."""
        # 使用数据集映射关系确定表名
        dataset = self.config.dataset
        if dataset not in DATASET_TABLE_MAPPING:
            logging.error(f"错误：未知数据集 '{dataset}'. 可用数据集: {list(DATASET_TABLE_MAPPING.keys())}")
            return

        table_name = DATASET_TABLE_MAPPING[dataset]
        logging.info(f"根据数据集 '{dataset}' 选择数据库表: '{table_name}'")

        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                # 删除其他类型的索引
                for other_type in ["hnsw", "ivfflat"]:
                    if other_type != index_type:
                        index_to_drop = f"{table_name}_feature_{other_type}_idx"
                        cursor.execute(f"DROP INDEX IF EXISTS {index_to_drop}")
                        conn.commit()
                        logging.info(f"Dropped index: {index_to_drop}")

                # 检查指定的索引是否已存在
                index_name = f"{table_name}_feature_{index_type}_idx"
                cursor.execute("""
                    SELECT 1
                    FROM pg_indexes
                    WHERE indexname = %s
                """, (index_name,))
                index_exists = cursor.fetchone()

                # 如果索引不存在，则创建
                if not index_exists:
                    if index_type == "hnsw":
                        # 使用模板创建 HNSW 索引
                        sql = HNSW_INDEX_CREATE_TEMPLATE.format(
                            concurrent=16,  # 默认使用1线程
                            table_name=table_name,
                            index_type=index_type,
                            ef_construction=HNSW_EF_CONSTRUCTION
                        )
                    elif index_type == "ivfflat":
                        # 使用模板创建 IVF-Flat 索引，根据数据集选择适当的簇数
                        clusters = DATASET_CLUSTERS_MAPPING.get(dataset, 100)  # 默认使用100簇
                        sql = IVFFLAT_INDEX_CREATE_TEMPLATE.format(
                            concurrent=16,  # 默认使用1线程
                            table_name=table_name,
                            clusters=clusters
                        )

                    # 执行创建索引的SQL
                    cursor.execute(sql)
                    conn.commit()
                    logging.info(f"Created index: {table_name}_feature_{index_type}_idx on table {table_name}")
                else:
                    logging.info(f"Index already exists: {index_name} on table {table_name}")

    def close_pool(self):
        """Close the connection pool."""
        self.pool.closeall()
        logging.info("Database connection pool closed.")


# 终止指定的perf进程
def terminate_perf_process(pid, perf_type='perf', timeout=5):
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

        # 验证进程是否为所需类型的perf
        if not cmd_output or 'perf' not in cmd_output:
            logging.warning(f"PID {pid}不是一个perf进程: {cmd_output}")
            return False

        # 验证进程是否为特定类型的perf
        if perf_type != 'perf':
            perf_type_str = perf_type.lower()
            if perf_type_str not in cmd_output.lower():
                logging.warning(f"PID {pid}不是一个perf {perf_type}进程: {cmd_output}")
                return False
    except Exception as e:
        logging.error(f"验证perf进程失败: {e}")
        return False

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
            time.sleep(5)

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

        return True
    except Exception as e:
        logging.error(f"终止perf进程 {pid} 时出错: {e}")
        return False


# Performance Monitoring Class
class PerformanceMonitor:
    _instance = None
    _is_running = False
    _mpstat_proc = None
    _smem_proc = None

    def __new__(cls, config: Config, mpstat_file: Path, smem_file: Path, enable_mpstat=True, enable_smem=True):
        if cls._instance is None:
            cls._instance = super(PerformanceMonitor, cls).__new__(cls)
            cls._instance.config = config
            cls._instance.stop_event = threading.Event()
            cls._instance.threads = []
            cls._instance.mpstat_file = mpstat_file
            cls._instance.smem_file = smem_file
            cls._instance.enable_mpstat = enable_mpstat
            cls._instance.enable_smem = enable_smem

            logging.info(f"性能监控配置：enable_mpstat={enable_mpstat}, enable_smem={enable_smem}")

            # 获取cgroup的cpuset.cpus值
            cls._instance.cpuset = get_cgroup_cpuset(cgroup_name)
            cls._instance.cpu_list = parse_cpuset(cls._instance.cpuset)
            logging.info(f"将监控以下CPU核心: {cls._instance.cpu_list}")
        return cls._instance

    def __init__(self, config: Config, mpstat_file: Path, smem_file: Path, enable_mpstat=True, enable_smem=True):
        pass  # 初始化已在 __new__ 中完成

    def start(self):
        """Start performance monitoring threads."""
        if PerformanceMonitor._is_running:
            logging.warning("性能监控已在运行中，请勿重复启动")
            return

        logging.info("启动性能监控...")
        PerformanceMonitor._is_running = True
        self.stop_event.clear()

        # 根据配置启动mpstat监控线程
        if self.enable_mpstat:
            mpstat_thread = threading.Thread(target=self._record_mpstat)
            mpstat_thread.daemon = True
            mpstat_thread.start()
            self.threads.append(mpstat_thread)
            logging.info(f"mpstat监控已启动，数据将记录到 {self.mpstat_file}")
        else:
            logging.info("mpstat监控已禁用")

        # 根据配置启动smem监控线程
        if self.enable_smem:
            smem_thread = threading.Thread(target=self._record_smem)
            smem_thread.daemon = True
            smem_thread.start()
            self.threads.append(smem_thread)
            logging.info(f"smem监控已启动，数据将记录到 {self.smem_file}")
        else:
            logging.info("smem监控已禁用")

        logging.info("性能监控配置完成")

    def stop(self):
        """Stop performance monitoring threads."""
        if not PerformanceMonitor._is_running:
            logging.info("Performance monitoring is not running.")
            return

        logging.info("停止性能监控...")
        self.stop_event.set()

        if PerformanceMonitor._mpstat_proc and PerformanceMonitor._mpstat_proc.poll() is None:
            try:
                os.kill(PerformanceMonitor._mpstat_proc.pid, signal.SIGKILL)
                logging.info(f"Killed mpstat process {PerformanceMonitor._mpstat_proc.pid}")
            except Exception as e:
                logging.error(f"Error killing mpstat: {e}")

        for thread in self.threads:
            thread.join(timeout=5)
            if thread.is_alive():
                logging.warning(f"{thread.name} still running")

        if PerformanceMonitor._smem_proc and PerformanceMonitor._smem_proc.poll() is None:
            try:
                os.kill(PerformanceMonitor._smem_proc.pid, signal.SIGKILL)
                logging.info(f"Killed smem process {PerformanceMonitor._smem_proc.pid}")
            except Exception as e:
                logging.error(f"Error killing smem: {e}")

        PerformanceMonitor._is_running = False

    def _record_mpstat(self):
        logging.info("Starting mpstat recording.")

        # 构建mpstat命令，根据cgroup的cpuset.cpus指定要监控的CPU核心
        mpstat_cmd = ["mpstat"]

        if self.cpu_list == ["ALL"]:
            mpstat_cmd.extend(["-P", "ALL"])
            logging.info("监控所有CPU核心")
        else:
            # 对于特定的CPU核心，使用逗号分隔的列表
            cpu_param = ",".join(self.cpu_list)
            mpstat_cmd.extend(["-P", cpu_param])
            logging.info(f"仅监控以下CPU核心: {cpu_param}")

        # 添加采样间隔
        mpstat_cmd.append("1")

        logging.info(f"执行mpstat命令: {' '.join(mpstat_cmd)}")

        with open(self.mpstat_file, "w", newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "CPU", "%usr", "%nice", "%sys", "%iowait",
                            "%irq", "%soft", "%steal", "%guest", "%gnice", "%idle"])
            PerformanceMonitor._mpstat_proc = subprocess.Popen(mpstat_cmd, stdout=subprocess.PIPE,
                                                              stderr=subprocess.PIPE, text=True)
            for line in iter(PerformanceMonitor._mpstat_proc.stdout.readline, ''):
                if self.stop_event.is_set():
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
                    f.flush()
                except Exception as e:
                    logging.error(f"Error parsing mpstat line: {e}")
        if PerformanceMonitor._mpstat_proc:
            PerformanceMonitor._mpstat_proc.terminate()
        logging.info("mpstat recording stopped.")

    def _record_smem(self):
        logging.info("Starting smem recording.")
        with open(self.smem_file, "w", newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "postgres_uss_kb", "postgres_pss_kb", "postgres_rss_kb"])

            # 获取当前使用的PostgreSQL用户名（从config中获取而不是全局变量）
            pg_user = self.config.db_config.get("user", PG_USER)
            logging.info(f"监控PostgreSQL进程，用户名: {pg_user}")

            while not self.stop_event.is_set():
                try:
                    # 尝试两种不同的命令参数组合以提高兼容性
                    try:
                        # 方法1: 使用进程名称过滤，通常更可靠
                        output = subprocess.check_output(["smem", "-P", "postgres", "-c", "pid user uss pss rss"], text=True)
                    except:
                        # 方法2: 按用户过滤，备选方案
                        output = subprocess.check_output(["smem", "-u", "-w"], text=True)

                    uss_total = 0
                    pss_total = 0
                    rss_total = 0
                    found_process = False

                    for line in output.splitlines():
                        # 检查行是否包含"postgres"进程或指定的用户名
                        if "postgres" in line or pg_user in line:
                            found_process = True
                            parts = line.strip().split()

                            # 确保有足够的列，并尝试不同的格式
                            if len(parts) >= 6:  # User模式: User Count Swap USS PSS RSS
                                try:
                                    uss_total += int(parts[3])  # USS列
                                    pss_total += int(parts[4])  # PSS列
                                    rss_total += int(parts[5])  # RSS列
                                except ValueError as e:
                                    logging.warning(f"无法解析内存数据: {line}, 错误: {e}")
                            elif len(parts) >= 5:  # 进程模式: PID User USS PSS RSS
                                try:
                                    uss_total += int(parts[2])  # USS列
                                    pss_total += int(parts[3])  # PSS列
                                    rss_total += int(parts[4])  # RSS列
                                except ValueError as e:
                                    logging.warning(f"无法解析内存数据: {line}, 错误: {e}")

                    if not found_process:
                        logging.warning(f"未找到PostgreSQL进程（用户名: {pg_user}）")

                    writer.writerow([
                        datetime.now(shanghai_tz).timestamp(),
                        uss_total,
                        pss_total,
                        rss_total
                    ])
                    f.flush()

                    if found_process:
                        logging.debug(f"已记录PostgreSQL内存使用情况: USS={uss_total}KB, PSS={pss_total}KB, RSS={rss_total}KB")

                except Exception as e:
                    logging.error(f"smem记录过程中出错: {str(e)}")

                # 等待下一次采样
                time.sleep(2)

        logging.info("smem recording stopped.")

    def analyze_performance(self, start_time: float, end_time: float):
        """
        分析在给定时间窗口内的性能数据

        参数：
            start_time：开始时间（Unix时间戳）
            end_time：结束时间（Unix时间戳）

        返回：
            包含CPU和内存使用情况的字典
        """
        logging.info(f"分析性能数据：时间窗口 {start_time} 到 {end_time}")

        # 初始化返回数据结构
        result = {
            "avg_total_cpu": 0.0,
            "avg_per_core": {},
            "mem_usage_uss": 0.0,
            "mem_usage_pss": 0.0,
            "mem_usage_rss": 0.0
        }

        # 初始化数据结构
        total_cpu_utils = {"%usr": [], "%sys": []}
        core_utils = defaultdict(lambda: {"%usr": [], "%sys": []})
        mem_uss = []
        mem_pss = []
        mem_rss = []
        all_cores_total_util = []

        # 如果禁用了mpstat监控，直接返回默认值
        if not self.enable_mpstat:
            logging.info("mpstat监控已禁用，使用默认CPU数据")
        else:
            # 如果启用了mpstat监控，尝试分析数据
            try:
                if os.path.exists(self.mpstat_file):
                    with open(self.mpstat_file, "r", encoding="utf-8") as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            timestamp = float(row["timestamp"])
                            if start_time <= timestamp <= end_time:
                                # 只处理在时间范围内的数据
                                cpu = row["CPU"]

                                # 跳过汇总行 (all)
                                if cpu.lower() == "all":
                                    continue

                                # 如果我们只监控特定的CPU核心，确保只处理这些核心的数据
                                if self.cpu_list != ["ALL"] and cpu not in self.cpu_list:
                                    continue

                                usr = float(row["%usr"])
                                sys = float(row["%sys"])

                                # 收集总体CPU利用率数据
                                total_cpu_utils["%usr"].append(usr)
                                total_cpu_utils["%sys"].append(sys)

                                # 收集每个核心的CPU利用率数据
                                core_utils[cpu]["%usr"].append(usr)
                                core_utils[cpu]["%sys"].append(sys)

                                # 收集总利用率数据用于计算全局标准差
                                all_cores_total_util.append(usr + sys)
                else:
                    logging.warning(f"mpstat文件不存在: {self.mpstat_file}")
            except Exception as e:
                logging.error(f"Error analyzing mpstat data: {e}")

        # 如果禁用了smem监控，直接返回默认值
        if not self.enable_smem:
            logging.info("smem监控已禁用，使用默认内存数据")
        else:
            # 如果启用了smem监控，尝试分析数据
            try:
                if os.path.exists(self.smem_file):
                    with open(self.smem_file, "r", encoding="utf-8") as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            timestamp = float(row["timestamp"])
                            if start_time <= timestamp <= end_time:
                                mem_uss.append(float(row["postgres_uss_kb"]))
                                mem_pss.append(float(row["postgres_pss_kb"]))
                                mem_rss.append(float(row["postgres_rss_kb"]))
                else:
                    logging.warning(f"smem文件不存在: {self.smem_file}")
            except Exception as e:
                logging.error(f"Error analyzing smem data: {e}")

        # 计算平均值和标准差
        avg_total_cpu = 0
        if total_cpu_utils["%usr"] and total_cpu_utils["%sys"]:
            avg_usr = np.mean(total_cpu_utils["%usr"])
            avg_sys = np.mean(total_cpu_utils["%sys"])
            avg_total_cpu = avg_usr + avg_sys

        # 计算全局标准差
        global_std_total = round(float(np.std(all_cores_total_util)), 2) if all_cores_total_util else 0.0

        avg_per_core = {}
        for core, data in core_utils.items():
            if data["%usr"] and data["%sys"]:
                core_avg_usr = round(float(np.mean(data["%usr"])), 2)
                core_avg_sys = round(float(np.mean(data["%sys"])), 2)
                core_std_usr = round(float(np.std(data["%usr"])), 2)
                core_std_sys = round(float(np.std(data["%sys"])), 2)

                # 计算核心总利用率的局部标准差
                total_util = [u + s for u, s in zip(data["%usr"], data["%sys"])]
                local_std_total = round(float(np.std(total_util)), 2) if total_util else 0.0

                avg_per_core[core] = {
                    "avg_usr": core_avg_usr,
                    "avg_sys": core_avg_sys,
                    "std_usr": core_std_usr,
                    "std_sys": core_std_sys,
                    "total": core_avg_usr + core_avg_sys,
                    "local_std": local_std_total,
                    "global_std": global_std_total
                }

        avg_mem_uss = 0
        avg_mem_pss = 0
        avg_mem_rss = 0
        if mem_uss and mem_pss and mem_rss:
            # 将KB转换为MB，保留两位小数
            avg_mem_uss = round(np.mean(mem_uss) / 1024, 2)
            avg_mem_pss = round(np.mean(mem_pss) / 1024, 2)
            avg_mem_rss = round(np.mean(mem_rss) / 1024, 2)

        # 记录监控的CPU核心数量
        monitored_cores = len(core_utils)

        logging.info(f"Performance analysis: avg_total_cpu={avg_total_cpu:.2f}%, "
                    f"monitored_cores={monitored_cores}, global_std={global_std_total:.2f}%, "
                    f"avg_mem_uss={avg_mem_uss:.2f}MB, "
                    f"avg_mem_pss={avg_mem_pss:.2f}MB, avg_mem_rss={avg_mem_rss:.2f}MB")

        result["avg_total_cpu"] = avg_total_cpu
        result["avg_per_core"] = avg_per_core
        result["mem_usage_uss"] = avg_mem_uss
        result["mem_usage_pss"] = avg_mem_pss
        result["mem_usage_rss"] = avg_mem_rss
        result["monitored_cores"] = monitored_cores
        result["cpuset"] = self.cpuset
        result["global_std"] = global_std_total

        # 日志记录分析结果
        logging.info(f"性能数据分析完成：CPU: {avg_total_cpu:.2f}%, 内存USS: {avg_mem_uss:.2f}MB")

        return result


# Query Execution Class
class QueryExecutor:
    def __init__(self, db_manager: DatabaseManager, config: Config):
        self.db_manager = db_manager
        self.config = config
        self._perf_process = None
        self._strace_process = None
        self._perf_stat_process = None
        self._dynamic_perf_monitor = None  # 初始化动态监控器
        self._ann_table_name = DATASET_TABLE_MAPPING.get(config.dataset, "")

    def _execute_file_queries(self, file_name: str, queries: List[str], index_type: str, concurrency: int,
                              use_perf: bool = True, run_number: int = 1,
                              enable_perf_stat: bool = True, enable_perf_record: bool = False) -> Dict:
        execution_time = 0.0
        perf_record_file = None
        perf_stat_file = None
        strace_file = None
        timestamp = datetime.now(shanghai_tz).strftime('%Y%m%d_%H%M%S')

        # 准备性能监控文件路径，但先不启动
        perf_record_file = None
        perf_stat_file = None
        strace_file = None

        if use_perf:
            # 创建性能记录文件路径
            perf_record_file = self.config.result_dir / f"perf_record_{index_type}_{concurrency}_{file_name}_{timestamp}.data"
            perf_stat_file = self.config.result_dir / f"perf_stat_{index_type}_{concurrency}_{file_name}_{timestamp}.txt"
            strace_file = self.config.result_dir / f"strace_{index_type}_{concurrency}_{file_name}_{timestamp}.txt"

            # 先不启动perf监控，等查询线程建立连接后再启动
            logging.info(f"Run {run_number}/{self.config.total_runs}: 准备性能监控文件，文件 {file_name}")

        start_time = time.time()
        query_queue = queue.Queue()

        # 使用Config中的固定执行时间
        end_execution_time = start_time + self.config.fixed_execution_time

        # 初始化计数器，用于跟踪查询执行次数
        total_query_count = 0

        # 循环填充队列，直到达到执行时间
        logging.info(f"将执行查询循环，固定执行时间为 {self.config.fixed_execution_time} 秒")

        # 初始填充队列
        for vector_value in queries:
            query_queue.put(vector_value)
            # 移除这里的计数，避免重复计数
            # total_query_count += 1

        def worker():
            worker_time = 0.0
            query_timestamps = []  # 存储每个查询的时间戳信息
            worker_query_count = 0  # 该工作线程执行的查询数量

            with self.db_manager.get_connection() as conn:
                with conn.cursor() as cursor:
                    if index_type == "hnsw":
                        cursor.execute("SET hnsw.ef_search = %s", (HNSW_EF_SEARCH,))
                        logging.info(f"Session parameter set for hnsw: hnsw.ef_search={HNSW_EF_SEARCH}")
                    elif index_type == "ivfflat":
                        cursor.execute("SET ivfflat.probes = %s", (IVFFLAT_DEFAULT_PROBES,))
                        logging.info(f"Session parameter set for ivfflat: ivfflat.probes={IVFFLAT_DEFAULT_PROBES}")

                    prepared_query_name = f"lab2_ann_query_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex}"
                    cursor.execute(f"""
                        PREPARE {prepared_query_name}(vector) AS
                        SELECT id
                        FROM {self._ann_table_name}
                        ORDER BY value <-> $1
                        LIMIT {self.config.top_k}
                    """)
                    logging.info(
                        f"Prepared query {prepared_query_name}: SELECT id FROM {self._ann_table_name} "
                        f"ORDER BY value <-> $1 LIMIT {self.config.top_k}"
                    )
                    # 数据库连接已建立，记录日志
                    logging.debug(f"Worker线程已建立数据库连接，进程PID: {os.getpid()}")
                    # 只要未达到总执行时间，就继续执行
                    while time.time() < end_execution_time:
                        try:
                            # 如果队列为空，重新填充
                            if query_queue.empty():
                                for vector_value in queries:
                                    query_queue.put(vector_value)

                            vector_value = query_queue.get_nowait()
                            exec_time, start_timestamp, end_timestamp = self._execute_query(cursor, vector_value, prepared_query_name)
                            worker_time += exec_time
                            worker_query_count += 1

                            # 记录查询的时间戳信息
                            query_timestamps.append({
                                'query': vector_value,
                                'start_timestamp': start_timestamp,
                                'end_timestamp': end_timestamp,
                                'execution_time': exec_time
                            })
                            query_queue.task_done()
                        except queue.Empty:
                            # 队列为空，但可能是其他线程正在消费，稍等后继续
                            time.sleep(0.01)
                            continue
                        except Exception as e:
                            logging.error(f"Error executing query: {e}")
                            query_queue.task_done()
                            # 不抛出异常，继续尝试执行其他查询
                            continue
                    try:
                        cursor.execute(f"DEALLOCATE {prepared_query_name}")
                    except Exception as e:
                        logging.debug(f"Failed to deallocate prepared statement {prepared_query_name}: {e}")

            logging.info(f"工作线程执行了 {worker_query_count} 个查询")
            return worker_time, query_timestamps

        # *** 关键修改：在启动查询线程前先启动perf监控 ***
        if use_perf:
            # 先启动perf监控，确保能监控到完整的查询过程
            if enable_perf_stat:
                self._start_perf_stat_recording(perf_stat_file)
                logging.info(f"Run {run_number}/{self.config.total_runs}: 在查询开始前启动perf stat监控")

            if enable_perf_record:
                self._start_perf_recording(perf_record_file)
                logging.info(f"Run {run_number}/{self.config.total_runs}: 在查询开始前启动perf record监控")

            # 启动strace（暂时注释掉）
            # self._start_strace_recording(strace_file)
            # logging.info(f"Run {run_number}/{self.config.total_runs}: 在查询开始前启动perf trace监控")

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(worker) for _ in range(concurrency)]

            # 启动工作线程后等待2秒，让查询稳定运行
            logging.info(f"查询线程已启动，等待2秒让查询稳定运行...")
            time.sleep(2.0)  # 缩短等待时间到2秒
            after_start_pids = get_cgroup_pids(cgroup_name)
            logging.info(f"查询稳定运行2秒后检测到{len(after_start_pids)}个进程")

            # 如果使用动态监控，给监控器时间来检测进程
            if hasattr(self, '_dynamic_perf_monitor') and self._dynamic_perf_monitor:
                # 由于查询已经稳定运行，动态监控器应该能立即检测到进程
                time.sleep(0.5)
                logging.info("已等待0.5秒让动态监控器检测查询进程")

            thread_times = []
            all_query_timestamps = []  # 收集所有线程的查询时间戳

            for future in as_completed(futures):
                try:
                    thread_time, query_timestamps = future.result()
                    thread_times.append(thread_time)
                    all_query_timestamps.extend(query_timestamps)
                    # 只在这里计数，确保只统计实际执行的查询
                    total_query_count += len(query_timestamps)
                except Exception as e:
                    logging.error(f"Thread execution failed: {e}")
                    # 不抛出异常，继续处理其他线程的结果

            # 使用最长的线程执行时间作为查询执行时间
            # 这更准确地反映了在并发环境中的实际查询执行时间
            execution_time = max(thread_times) if thread_times else 0
            # 记录所有线程的总时间，用于调试
            total_thread_time = sum(thread_times)
            logging.info(f"Max thread time: {execution_time:.2f}s, Total thread time: {total_thread_time:.2f}s")

        total_execution_time = time.time() - start_time
        logging.info(f"Total execution time for file {file_name}: {total_execution_time:.2f} seconds")
        logging.info(f"Total queries executed: {total_query_count}")

        function_calls = []
        syscall_stats = []
        perf_stat_data = {}

        if use_perf:
            # 根据传入的参数决定是否停止并解析性能监控
            # 如果启用了perf stat，停止并解析相应数据
            if enable_perf_stat:
                self._stop_perf_stat_recording()

                # 解析perf stat数据
                if perf_stat_file and os.path.exists(perf_stat_file):
                    # 如果使用了动态监控，优先解析merged文件
                    merged_file = Path(str(perf_stat_file) + ".merged")
                    if merged_file.exists():
                        perf_stat_data = self._parse_perf_stat_merged(merged_file)
                        logging.info(f"Run {run_number}/{self.config.total_runs}: 解析了合并的perf stat数据 ({merged_file})")
                    else:
                        perf_stat_data = self._parse_perf_stat(perf_stat_file)
                        logging.info(f"Run {run_number}/{self.config.total_runs}: 解析了perf stat数据")

            # 如果启用了perf record，停止并解析相应数据
            if enable_perf_record:
                self._stop_perf_recording()

                # 解析perf record数据
                if perf_record_file and os.path.exists(perf_record_file):
                    # 处理record结果
                    function_calls = self._parse_perf_report(perf_record_file)
                    logging.info(f"Run {run_number}/{self.config.total_runs}: 解析了perf record数据")

            # 注释掉的strace相关代码
            # self._stop_strace_recording()
            # if strace_file and os.path.exists(strace_file):
            #     syscall_stats = self._parse_perf_trace_log_with_timeout(strace_file)

            #     # 解析perf trace数据
            #     if strace_file and strace_file.exists():
            #         file_size = strace_file.stat().st_size
            #         logging.info(f"开始解析perf trace日志文件: {strace_file}，文件大小: {file_size/1024/1024:.2f} MB")

            #     # 处理trace结果
            #     syscall_stats = self._parse_perf_trace_log(strace_file)
            #     logging.info(f"Run {run_number}/{self.config.total_runs}: 解析了perf trace数据")


            #         try:
            #             # 设置超时机制解析perf trace日志，不传递查询时间戳
            #             syscall_stats = self._parse_perf_trace_log_with_timeout(strace_file)
            #             logging.info("perf trace日志解析完成")
            #         except Exception as e:
            #             logging.error(f"解析perf trace日志时出错: {e}")
            #             logging.error(traceback.format_exc())
            #             syscall_stats = {}  # 出错时使用空结果
            #     else:
            #         logging.warning(f"perf trace日志文件不存在或为空: {strace_file}")
            #         syscall_stats = {}
        return {
            "file_name": file_name,
            "index_type": index_type,
            "concurrency": concurrency,
            "start_time": start_time,
            "total_execution_time": total_execution_time,
            "query_execution_time": execution_time,
            "num_queries": len(queries),
            "total_queries_executed": total_query_count,
            "function_calls": function_calls,
            "syscall_stats": syscall_stats,
            "perf_stat_data": perf_stat_data,
            # 根据实际启用的性能监控选项设置run_type
            "run_type": "stat" if enable_perf_stat else ("record" if enable_perf_record else "normal")
        }

    def _start_perf_recording(self, perf_record_file: Path):
        """启动 perf record 记录进程"""
        if self._perf_process and self._perf_process.poll() is None:
            logging.warning("Perf process is already running. Stopping it first.")
            self._stop_perf_recording()

        # 创建日志文件路径
        perf_record_log = perf_record_file.with_suffix('.log')

        # 获取当前使用的PostgreSQL用户名（从config中获取而不是全局变量）
        pg_user = self.config.db_config.get("user", PG_USER)
        logging.info(f"使用用户 '{pg_user}' 启动perf record")

        # 使用sudo启动perf record
        perf_report_cmd = [
            "sudo", "bash", "-c",
            f"exec perf record -F 499 -e cpu-clock -a -u {pg_user} -o {perf_record_file}"
        ]

        with open(perf_record_log, 'w') as log_file:
            self._perf_process = subprocess.Popen(
                perf_report_cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True
            )

        logging.info(f"Started perf record recording to {perf_record_file}")

    def _stop_perf_recording(self):
        """停止 perf record 记录进程"""
        if not self._perf_process or self._perf_process.poll() is not None:
            logging.warning("No perf process to stop.")
            return

        try:
            # 使用通用函数终止perf record进程
            if hasattr(self._perf_process, 'pid'):
                terminate_perf_process(self._perf_process.pid, 'record')
            else:
                logging.warning("perf record进程没有有效的PID")

        except Exception as e:
            logging.error(f"停止perf record记录时出错: {e}")
        finally:
            self._perf_process = None
            logging.info("perf record记录已停止")

    def _start_strace_recording(self, strace_file: Path):
        """启动 perf trace 记录进程，使用 -u postgres 参数"""
        if self._strace_process and self._strace_process.poll() is not None:
            logging.warning("Perf trace process is already running. Stopping it first.")
            self._stop_strace_recording()

        # 获取当前使用的PostgreSQL用户名（从config中获取而不是全局变量）
        pg_user = self.config.db_config.get("user", PG_USER)
        logging.info(f"使用用户 '{pg_user}' 启动perf trace")

        # 使用 perf trace 替代 strace，跟踪 postgres 用户的所有进程
        trace_cmd = [
            "sudo", "perf", "trace", "-s", "-u", pg_user,
            "-o", str(strace_file),
            "--duration", "0"  # 持续运行直到被终止
        ]

        self._strace_process = subprocess.Popen(
            trace_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        logging.info(f"Started perf trace recording to {strace_file} for postgres user processes")

    def _stop_strace_recording(self):
        """停止 perf trace 记录进程"""
        if not self._strace_process or self._strace_process.poll() is not None:
            logging.warning("No perf trace process to stop.")
            return

        try:
            # 使用通用函数终止perf trace进程
            if hasattr(self._strace_process, 'pid'):
                terminate_perf_process(self._strace_process.pid, 'trace')
            else:
                logging.warning("perf trace进程没有有效的PID")

            # 尝试获取进程的输出
            try:
                stdout, stderr = self._strace_process.communicate(timeout=5)
                if stdout:
                    logging.info(f"perf trace stdout: {stdout}")
                if stderr:
                    logging.info(f"perf trace stderr: {stderr}")
            except subprocess.TimeoutExpired:
                logging.warning("无法获取perf trace进程的输出")
            except Exception as e:
                logging.error(f"获取perf trace输出时出错: {e}")

        except Exception as e:
            logging.error(f"停止perf trace记录时出错: {e}")
        finally:
            self._strace_process = None
            logging.info("perf trace记录已停止")

    def _start_perf_stat_recording(self, perf_stat_file: Path):
        """启动 perf stat 记录进程，使用控制组监控 PostgreSQL 进程"""
        if self._perf_stat_process and self._perf_stat_process.poll() is not None:
            logging.warning("Perf stat process is already running. Stopping it first.")
            self._stop_perf_stat_recording()

        # 构建事件参数字符串
        events_str = ','.join(perf_events)

        # 在启动监控前，记录当前cgroup状态
        current_pids = get_cgroup_pids(cgroup_name)
        logging.info(f"perf stat启动时cgroup中进程数量: {len(current_pids)}")

        # 检查是否需要使用动态监控
        _, use_pid_mode = build_adaptive_perf_stat_command(events_str, perf_stat_file, cgroup_name, SUPPORT_PERF_STAT_G)

        if use_pid_mode:
            # 使用动态监控器来处理可能的PID变化
            logging.info("启动动态perf stat监控器（查询测试PID模式）")
            logging.info(f"初始监控{len(current_pids)}个进程，开始监控新增进程")

            self._dynamic_perf_monitor = DynamicPerfStatMonitor(
                events_str, perf_stat_file, cgroup_name, SUPPORT_PERF_STAT_G
            )
            self._perf_stat_process = self._dynamic_perf_monitor.start_monitoring()

            if self._perf_stat_process:
                logging.info(f"查询测试动态perf stat监控器已启动，主进程PID: {self._perf_stat_process.pid}")

                # 延迟一会，让动态监控器有时间检测和启动
                import time
                time.sleep(1.0)
                logging.info("动态监控器已经有1秒时间准备，继续查询执行")
            else:
                logging.warning("查询测试动态perf stat监控器启动失败")
        else:
            # 使用传统方式（支持-G参数或全局监控）
            logging.info("启动传统perf stat监控（查询测试cgroup模式）")
            perf_stat_cmd = build_perf_stat_command(events_str, perf_stat_file, cgroup_name, SUPPORT_PERF_STAT_G)
            self._perf_stat_process = subprocess.Popen(
                perf_stat_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            logging.info(f"已启动查询测试perf stat，PID: {self._perf_stat_process.pid}")
            logging.info(f"查询测试perf stat命令: {' '.join(perf_stat_cmd)}")

            # 初始化动态监控器为None（传统模式）
            self._dynamic_perf_monitor = None

        logging.info(f"Started perf stat recording to {perf_stat_file}")

    def _stop_perf_stat_recording(self):
        """停止 perf stat 记录进程"""
        if hasattr(self, '_dynamic_perf_monitor') and self._dynamic_perf_monitor:
            # 如果使用了动态监控器，停止它
            logging.info("停止查询测试动态perf stat监控器")
            self._dynamic_perf_monitor.stop_monitoring()
            self._dynamic_perf_monitor = None
            self._perf_stat_process = None
        elif self._perf_stat_process:
            # 传统模式的停止方法
            try:
                # 使用通用函数终止仍在运行的perf stat进程；如果已经退出，只收集输出。
                if self._perf_stat_process.poll() is None and hasattr(self._perf_stat_process, 'pid'):
                    terminate_perf_process(self._perf_stat_process.pid, 'stat')
                elif self._perf_stat_process.poll() is not None:
                    logging.info("查询测试perf stat进程已退出，直接收集输出")
                else:
                    logging.warning("查询测试perf stat进程没有有效的PID")

                # 尝试获取进程的输出
                try:
                    stdout, stderr = self._perf_stat_process.communicate(timeout=5)
                    if stdout:
                        logging.info(f"查询测试perf stat stdout: {stdout}")
                    if stderr:
                        logging.info(f"查询测试perf stat stderr: {stderr}")
                except subprocess.TimeoutExpired:
                    logging.warning("无法获取查询测试perf stat进程的输出")
                except Exception as e:
                    logging.error(f"获取查询测试perf stat输出时出错: {e}")

            except Exception as e:
                logging.error(f"停止查询测试perf stat记录时出错: {e}")
            finally:
                self._perf_stat_process = None
                logging.info("查询测试perf stat记录已停止")
        else:
            logging.warning("No perf stat process to stop.")

    def _parse_perf_trace_log(self, perf_trace_log_file: Path) -> dict:
        """解析 perf trace 日志文件，提取系统调用数据，解析使用-s参数的perf trace命令输出"""
        # 检查文件是否存在或为空
        if not perf_trace_log_file.exists() or perf_trace_log_file.stat().st_size == 0:
            logging.warning(f"Perf trace 日志文件不存在或为空: {perf_trace_log_file}")
            return {}

        try:
            # 添加文件大小日志
            file_size = perf_trace_log_file.stat().st_size
            logging.info(f"开始解析perf trace日志文件: {perf_trace_log_file}，文件大小: {file_size/1024/1024:.2f} MB")

            # 读取文件内容
            try:
                with open(perf_trace_log_file, 'r') as f:
                    logging.info("正在读取perf trace文件内容...")
                    content = f.read()
            except Exception as e:
                logging.error(f"读取perf trace文件内容时出错: {e}")
                return {}

            if not content.strip():
                logging.warning(f"Perf trace 日志文件内容为空: {perf_trace_log_file}")
                return {}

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
                        logging.debug(f"异常详情: {traceback.format_exc()}")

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
                logging.warning(f"未能从perf trace日志中解析出任何系统调用数据: {perf_trace_log_file}")
                # 尝试输出文件内容的前200个字符，帮助诊断问题
                if content:
                    logging.warning(f"文件内容前200个字符: {content[:200]}")
                    # 尝试输出一些匹配模式，帮助诊断问题
                    logging.warning(f"进程匹配模式: {process_pattern}")
                    # 尝试手动匹配第一个进程
                    first_match = re.search(process_pattern, content)
                    if first_match:
                        logging.warning(f"找到进程匹配: {first_match.groups()}")
                        # 尝试输出前10行内容，帮助诊断问题
                        first_10_lines = '\n'.join(lines[:min(10, len(lines))])
                        logging.warning(f"文件前10行内容:\n{first_10_lines}")
                    else:
                        logging.warning("未找到任何进程匹配")

                # 尝试更详细的调试信息
                logging.warning("启用更详细的调试信息，尝试逐行分析文件内容")
                for i, line in enumerate(lines[:20]):  # 只分析前20行
                    logging.warning(f"行 {i+1}: {line}")
                    # 检查是否是进程行
                    if re.search(process_pattern, line):
                        logging.warning(f"行 {i+1} 匹配进程模式")
                    # 检查是否是表头行
                    if "syscall" in line and "calls" in line and "errors" in line:
                        logging.warning(f"行 {i+1} 是表头行")
                        # 输出接下来的几行，帮助诊断问题
                        for j in range(i+1, min(i+6, len(lines))):
                            logging.warning(f"表头后的行 {j+1}: {lines[j]}")

            return results
        except Exception as e:
            logging.error(f"解析perf trace日志时发生异常: {e}")
            logging.error(traceback.format_exc())
            return {}

    def _parse_perf_trace_log_with_timeout(self, perf_trace_log_file: Path, timeout: int = 1000) -> dict:
        """
        解析 perf trace 日志文件，带有超时机制

        参数：
            perf_trace_log_file: perf trace 日志文件路径
            timeout: 超时时间（秒），默认1000秒

        返回：
            包含系统调用统计信息的字典
        """
        logging.info(f"使用超时机制解析 perf trace 日志文件，超时时间: {timeout} 秒")

        # 使用线程池执行器运行解析任务
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            # 提交解析任务
            future = executor.submit(self._parse_perf_trace_log, perf_trace_log_file)

            try:
                # 等待任务完成，设置超时时间
                result = future.result(timeout=timeout)
                logging.info(f"成功在 {timeout} 秒内解析完成 perf trace 日志文件")
                return result
            except concurrent.futures.TimeoutError:
                logging.error(f"解析 perf trace 日志文件超时（超过 {timeout} 秒）")
                # 取消任务
                future.cancel()
                # 返回空结果
                return {}
            except Exception as e:
                logging.error(f"解析 perf trace 日志文件时出错: {e}")
                logging.error(traceback.format_exc())
                return {}

    def _parse_perf_report(self, perf_record_file: Path) -> List[Dict]:
        perf_txt_file = perf_record_file.with_suffix(".txt")
        perf_report_command = ["sudo", "perf", "report", "-i", str(perf_record_file), "--stdio"]
        try:
            with open(perf_txt_file, "w") as txt_file:
                subprocess.run(perf_report_command, stdout=txt_file, stderr=subprocess.PIPE, text=True, check=False)
        except subprocess.CalledProcessError as e:
            logging.error(f"Error running perf report on {perf_record_file}: {e.stderr}")
            return []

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

    def _parse_perf_stat_merged(self, merged_file: Path) -> Dict:
        """解析合并后的 perf stat 输出文件，将多个文件的数据汇总"""
        total_event_data = {}
        total_duration = 0.0
        file_count = 0

        try:
            if not merged_file.exists() or merged_file.stat().st_size == 0:
                logging.warning(f"合并的perf stat文件不存在或为空: {merged_file}")
                return {"duration": 0.0, "events": {}}

            with open(merged_file, 'r') as f:
                content = f.read()

                if not content.strip():
                    logging.warning(f"合并的perf stat文件内容为空: {merged_file}")
                    return {"duration": 0.0, "events": {}}

                # 分割不同文件的数据块
                sections = re.split(r'# === 查询测试文件 \d+:', content)

                for section_idx, section in enumerate(sections):
                    if not section.strip() or section_idx == 0:  # 跳过第一个空白部分
                        continue

                    file_count += 1
                    logging.debug(f"处理第 {file_count} 个perf stat数据块")

                    # 提取执行时间
                    time_patterns = [
                        r'(\d+\.\d+) seconds time elapsed',
                        r'(\d+\.\d+) seconds elapsed',
                        r'Time elapsed: (\d+\.\d+) sec',
                    ]

                    section_duration = 0.0
                    for pattern in time_patterns:
                        time_match = re.search(pattern, section)
                        if time_match:
                            section_duration = float(time_match.group(1))
                            break

                    # 累加总时间（使用最大值而不是累加，因为这些进程是同时运行的）
                    if section_duration > total_duration:
                        total_duration = section_duration

                    # 提取各种事件计数并累加
                    # Corrected parsing logic from test_parser.py
                    for line in section.splitlines():
                        line = line.strip()
                        if not line or not line[0].isdigit():
                            continue

                        if 'seconds time elapsed' in line:
                            continue

                        line_no_comment = line.split('#')[0].strip()
                        parts = line_no_comment.split()

                        if len(parts) < 2:
                            continue

                        try:
                            value_str = parts[0].replace(',', '')
                            value = float(value_str) if '.' in value_str else int(value_str)

                            # Reconstruct the event name, handling multi-word events
                            if parts[1] == 'msec':
                                event_name = ' '.join(parts[2:])
                            else:
                                event_name = ' '.join(parts[1:])

                            total_event_data[event_name] = total_event_data.get(event_name, 0) + value
                        except (ValueError, IndexError) as e:
                            logging.debug(f"Could not parse line: '{line}', Error: {e}")

        except Exception as e:
            logging.error(f"Error parsing merged perf stat file {merged_file}: {e}")
            logging.error(traceback.format_exc())

        if not total_event_data:
            logging.warning(f"No event data parsed from merged file {merged_file}")
        else:
            logging.info(f"Successfully parsed {len(total_event_data)} events from {file_count} perf stat files")
            logging.info(f"合并后的总执行时间: {total_duration}秒")

        return {
            "duration": total_duration,
            "events": total_event_data,
            "file_count": file_count
        }

    def _parse_perf_stat(self, perf_stat_file: Path) -> Dict:
        """解析 perf stat 输出文件，提取事件数据和时间消耗"""
        event_data = {}
        duration = 0.0

        try:
            if not perf_stat_file.exists() or perf_stat_file.stat().st_size == 0:
                logging.warning(f"Perf stat 文件不存在或为空: {perf_stat_file}")
                return {"duration": 0.0, "events": {}}

            with open(perf_stat_file, 'r') as f:
                content = f.read()

                if not content.strip():
                    logging.warning(f"Perf stat 文件内容为空: {perf_stat_file}")
                    return {"duration": 0.0, "events": {}}

                # 提取执行时间 - 支持多种格式
                time_patterns = [
                    r'(\d+\.\d+) seconds time elapsed',  # 标准格式
                    r'(\d+\.\d+) seconds elapsed',       # 另一种常见格式
                    r'Time elapsed: (\d+\.\d+) sec',     # 某些系统上的格式
                ]

                for pattern in time_patterns:
                    time_match = re.search(pattern, content)
                    if time_match:
                        duration = float(time_match.group(1))
                        break

                # 提取各种事件计数
                for line in content.split('\n'):
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue

                    # 移除注释部分
                    if '#' in line:
                        line = line.split('#')[0].strip()

                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            # 处理值部分，移除逗号并处理单位
                            value_str = parts[0].replace(',', '')

                            # 处理科学计数法和单位
                            if 'e+' in value_str.lower() or 'e-' in value_str.lower():
                                value = float(value_str)
                            elif value_str.endswith('K') or value_str.endswith('k'):
                                value = float(value_str[:-1]) * 1000
                            elif value_str.endswith('M') or value_str.endswith('m'):
                                value = float(value_str[:-1]) * 1000000
                            elif value_str.endswith('G') or value_str.endswith('g'):
                                value = float(value_str[:-1]) * 1000000000
                            elif value_str == '<not':  # 处理 "<not counted>" 情况
                                continue
                            else:
                                value = float(value_str)

                            # 提取事件名称
                            event_name = parts[1]
                            # 如果事件名后面有更多描述，添加到事件名称中
                            i = 2
                            while i < len(parts) and not parts[i].startswith('#') and not parts[i].endswith('%'):
                                event_name += ' ' + parts[i]
                                i += 1

                            event_data[event_name] = value
                        except (ValueError, IndexError) as e:
                            logging.debug(f"无法解析行: '{line}', 错误: {e}")
                            continue
        except Exception as e:
            logging.error(f"Error parsing perf stat file {perf_stat_file}: {e}")
            logging.error(traceback.format_exc())

        if not event_data:
            logging.warning(f"No event data parsed from {perf_stat_file}")
        else:
            logging.info(f"Successfully parsed {len(event_data)} events from perf stat")

        return {
            "duration": duration,
            "events": event_data
        }

    def _load_queries(self) -> Dict[str, List[str]]:
        queries_by_file = {}
        dataset = self.config.dataset

        # 获取数据集对应的表名
        if dataset not in DATASET_TABLE_MAPPING:
            logging.error(f"错误：未知数据集 '{dataset}'. 可用数据集: {list(DATASET_TABLE_MAPPING.keys())}")
            return {}

        table_name = DATASET_TABLE_MAPPING[dataset]

        # 使用表名构建查询文件名，尝试几种可能的命名格式
        dataset_csv_patterns = [
            f"{dataset.lower()}.csv",             # nytimes.csv
            f"{dataset.lower()}-*.csv",          # nytimes-*.csv
            f"*{table_name}.csv",               # *nytimes_256_angular.csv
            f"*{table_name.replace('_', '-')}.csv"  # *nytimes-256-angular.csv
        ]

        found_files = False
        for pattern in dataset_csv_patterns:
            # 查找符合模式的CSV文件
            csv_files = list(self.config.query_dir.glob(pattern))
            if csv_files:
                found_files = True
                logging.info(f"使用模式 '{pattern}' 找到与数据集 '{dataset}' 匹配的文件: {[f.name for f in csv_files]}")
                break

        # 如果没有找到匹配的文件，尝试使用任何可用的CSV文件
        if not found_files:
            logging.warning(f"未找到与数据集 '{dataset}' 匹配的CSV文件。尝试使用目录中的任何CSV文件。")
            csv_files = list(self.config.query_dir.glob("*.csv"))
            if not csv_files:
                logging.error(f"在查询目录中没有找到任何CSV文件: {self.config.query_dir}")
                return {}

        # 处理找到的文件
        for csv_file in csv_files:
            try:
                # 尝试读取CSV文件
                features = pd.read_csv(csv_file)['value'].tolist()
                table_queries = []

                for feature in features:
                    # 确保特征向量格式正确
                    if isinstance(feature, str):
                        # 如果特征已经是字符串，检查格式
                        if not feature.startswith('[') or not feature.endswith(']'):
                            # 尝试将逗号分隔的字符串转换为正确的向量格式
                            try:
                                # 移除所有空格
                                feature = feature.replace(' ', '')
                                # 分割字符串并转换为浮点数列表
                                values = [float(x) for x in feature.split(',') if x]
                                # 创建正确的向量格式
                                formatted_feature = f"[{','.join(str(v) for v in values)}]"
                            except Exception as e:
                                logging.error(f"Error formatting feature vector: {e}, feature: {feature}")
                                continue
                        else:
                            # 已经是正确的格式
                            formatted_feature = feature
                    else:
                        # 如果是数字列表，直接转换为向量格式
                        try:
                            if isinstance(feature, list):
                                formatted_feature = f"[{','.join(str(v) for v in feature)}]"
                            else:
                                # 可能是 numpy 数组或其他类型
                                formatted_feature = f"[{feature}]"
                        except Exception as e:
                            logging.error(f"Error formatting feature vector: {e}, feature: {feature}")
                            continue

                    table_queries.append(formatted_feature)

                queries_by_file[csv_file.name] = table_queries
                logging.info(f"为数据集 '{dataset}' (表 '{table_name}') 从文件 {csv_file} 加载了 {len(table_queries)} 个查询")
            except Exception as e:
                logging.error(f"处理文件 {csv_file} 时出错: {e}")

        total_queries = sum(len(queries) for queries in queries_by_file.values())
        logging.info(f"Total loaded queries: {total_queries}")
        return queries_by_file

    def _execute_query(self, cursor, vector_value: str, prepared_query_name: str) -> Tuple[float, float, float]:
        try:
            if not vector_value.startswith('[') or not vector_value.endswith(']'):
                logging.error(f"Invalid feature vector format: {vector_value}")
                return 0.0, 0.0, 0.0

            # 记录SQL执行前的时间戳（Unix时间戳，与perf trace时间戳格式匹配）
            start_timestamp = time.time()

            cursor.execute(f"EXECUTE {prepared_query_name}(%s::vector)", (vector_value,))
            results = cursor.fetchall()

            # 记录SQL执行后的时间戳
            end_timestamp = time.time()
            execution_time = end_timestamp - start_timestamp

            if not results:
                logging.warning(f"No results returned for query")
            else:
                logging.debug(f"Query returned {len(results)} rows")

            # 返回执行时间、开始时间戳和结束时间戳
            return execution_time, start_timestamp, end_timestamp
        except psycopg2.ProgrammingError as e:
            logging.error(f"Error executing query: {e}")
            logging.error(f"Vector value: {vector_value}")
            raise
        except Exception as e:
            logging.error(f"Unexpected error: {e}")
            raise


# Result Management Class
class ResultManager:
    def __init__(self, config: Config, aggregate_csv: Optional[Path] = None, machine_name: Optional[str] = None):
        self.config = config
        self.timestamp = datetime.now(shanghai_tz).strftime('%Y%m%d_%H%M')
        self.config.result_dir.mkdir(parents=True, exist_ok=True)
        self.result_file = self.config.result_dir / f"search_results_{self.timestamp}.xlsx"
        self.csv_file = self.config.result_dir / f"search_results_{self.timestamp}.csv"
        self.file_exists = False
        self.results_list = []  # 存储所有结果
        # 全局聚合CSV路径（可选）
        self.aggregate_csv_file = aggregate_csv if isinstance(aggregate_csv, Path) else (Path(aggregate_csv) if aggregate_csv else None)
        # 机器名（可选，用于元数据）
        self.machine_name = machine_name

    def _format_result_row(self, result: Dict) -> Dict:
        """将单条结果格式化为标准行，列顺序固定，便于CSV聚合。"""
        # 解析出数据集名称（去掉.csv后缀）
        dataset = result["file_name"]
        if dataset.endswith('.csv'):
            dataset = dataset[:-4]

        # 构建事件数据
        perf_events_data = {}
        if "perf_stat_data" in result and result["perf_stat_data"] and "events" in result["perf_stat_data"]:
            events = result["perf_stat_data"]["events"]
            if isinstance(events, dict):
                for event_name in perf_events:
                    event_key = next((k for k in events.keys() if event_name in k), None)
                    perf_events_data[event_name] = events.get(event_key, 0)

        # 构建基本结果行
        row = {
            "machine": self.machine_name if self.machine_name else "",
            "arch": getattr(self.config, 'arch', ''),
            "dataset": dataset,
            "index_type": result["index_type"],
            "concurrency": result["concurrency"],
            "run_number": result.get("run_number", 1),
            "run_type": result.get("run_type", ""),
            "total_execution_time(s)": round(result["total_execution_time"], 3),
            "query_execution_time(s)": round(result["query_execution_time"], 3),
            "num_queries": result["num_queries"],
            "total_queries_executed": result.get("total_queries_executed", result["num_queries"]),
            # 在并发环境下，平均查询时间应该是：查询执行时间 / (实际执行的查询总数 / 并发度)
            # 这样可以得到每个查询的实际平均执行时间
            "avg_time_per_query(ms)": round(result["query_execution_time"] * 1000 / (result.get("total_queries_executed", result["num_queries"]) / result["concurrency"]), 3),
            # 吞吐量应该是：实际执行的查询总数 / 总执行时间
            # 这反映了系统每秒能处理的查询数量
            "throughput(qps)": round(result.get("total_queries_executed", result["num_queries"]) / result["total_execution_time"], 3),
            "avg_total_cpu": result["cpu_usage"]["%total"] if isinstance(result["cpu_usage"], dict) else result["cpu_usage"] if isinstance(result["cpu_usage"], (int, float)) else 0,
            "avg_per_core": str(result.get("per_core_cpu", "")),
            "memory_usage_uss_mb": result.get("memory_usage_uss", 0),
            "memory_usage_pss_mb": result.get("memory_usage_pss", 0),
            "memory_usage_rss_mb": result.get("memory_usage_rss", 0),
            "cpu_global_std": result.get("global_std", 0),
            "start_time": result.get("start_time", 0),
        }

        # 添加perf事件数据
        for event in perf_events:
            row[event] = perf_events_data.get(event, 0)

        # 添加函数调用和系统调用数据
        row["function_calls"] = str(result.get("function_calls", ""))
        row["system_calls"] = str(result.get("syscall_stats", ""))

        return row

    def save_results(self, results: List[Dict], format: str = "csv") -> None:
        """Save results to a standardized format."""
        if not results:
            logging.warning("No results to save")
            # 如果没有新结果，但已有存储的结果，仍然继续保存
            if not self.results_list:
                return
        else:
            # 添加所有结果到列表中
            self.results_list.extend(results)

        # 转换为标准格式的DataFrame
        formatted_results = [self._format_result_row(result) for result in self.results_list]

        # 创建DataFrame
        df = pd.DataFrame(formatted_results)

        # 保存到文件
        if format.lower() == "excel":
            df.to_excel(self.result_file, index=False, sheet_name="Search Results")
            logging.info(f"Results saved to {self.result_file}")
            self.file_exists = True
        elif format.lower() == "csv":
            # 保存原始CSV
            df.to_csv(self.csv_file, index=False)
            logging.info(f"Results saved to {self.csv_file}")

            # 同时生成一个更易读的CSV版本
            readable_csv_file = str(self.csv_file).replace('.csv', '_readable.csv')
            with open(readable_csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)

                # 写入表头，分组显示
                headers = [
                    "# 基础信息",
                    "dataset", "index_type", "concurrency", "run_number", "run_type",
                    "",
                    "# 时间性能",
                    "total_execution_time(s)", "query_execution_time(s)", "avg_time_per_query(ms)", "throughput(qps)",
                    "",
                    "# 查询统计",
                    "num_queries", "total_queries_executed",
                    "",
                    "# CPU和内存",
                    "avg_total_cpu", "memory_usage_uss_mb", "memory_usage_pss_mb", "memory_usage_rss_mb",
                    "",
                    "# 性能计数器",
                    "task-clock", "cycles", "instructions", "cache-misses", "cache-references",
                    "",
                    "# 其他信息",
                    "start_time", "cpu_global_std"
                ]

                # 只写入一次表头
                if not hasattr(self, '_readable_header_written'):
                    writer.writerow(headers)
                    self._readable_header_written = True

                # 写入数据行
                for _, row in df.iterrows():
                    data_row = [
                        "# 基础信息",
                        row.get("dataset", ""), row.get("index_type", ""),
                        row.get("concurrency", ""), row.get("run_number", ""), row.get("run_type", ""),
                        "",
                        "# 时间性能",
                        row.get("total_execution_time(s)", ""), row.get("query_execution_time(s)", ""),
                        row.get("avg_time_per_query(ms)", ""), row.get("throughput(qps)", ""),
                        "",
                        "# 查询统计",
                        row.get("num_queries", ""), row.get("total_queries_executed", ""),
                        "",
                        "# CPU和内存",
                        row.get("avg_total_cpu", ""), row.get("memory_usage_uss_mb", ""),
                        row.get("memory_usage_pss_mb", ""), row.get("memory_usage_rss_mb", ""),
                        "",
                        "# 性能计数器",
                        row.get("task-clock", ""), row.get("cycles", ""), row.get("instructions", ""),
                        row.get("cache-misses", ""), row.get("cache-references", ""),
                        "",
                        "# 其他信息",
                        row.get("start_time", ""), row.get("cpu_global_std", "")
                    ]
                    writer.writerow(data_row)

            logging.info(f"Readable results saved to {readable_csv_file}")
            self.file_exists = True

    def append_result(self, result: Dict, format: str = "csv") -> None:
        """Append a single result to the results list and save all results."""
        if not result:
            logging.warning("No result to append")
            return

        # 保存所有结果
        self.save_results([result], format)

        # 追加写入到全局聚合CSV（如果设置）
        try:
            if self.aggregate_csv_file:
                self.aggregate_csv_file.parent.mkdir(parents=True, exist_ok=True)
                row = self._format_result_row(result)
                df_row = pd.DataFrame([row])
                file_exists = self.aggregate_csv_file.exists() and self.aggregate_csv_file.stat().st_size > 0
                df_row.to_csv(self.aggregate_csv_file, index=False, mode='a' if file_exists else 'w', header=not file_exists)
                logging.info(f"Result appended to aggregate CSV: {self.aggregate_csv_file}")
        except Exception as e:
            logging.error(f"Failed to append result to aggregate CSV: {e}")

        logging.info(f"Result appended and all results saved to {self.result_file if format.lower() == 'excel' else self.csv_file}")


# Main Application Class
class SearchApplication:
    def __init__(self, args=None):
        # 如果提供了命令行参数，使用它们初始化配置
        self.config = Config.load_default(
            cgroup_name_param=args.cgroup_name if args else None,
            pg_user=args.pg_user if args else None,
            pg_port=args.pg_port if args else None,
            pg_dir=args.pg_dir if args else None,
            enable_smem=args.enable_smem if args else None,
            enable_mpstat=args.enable_mpstat if args else None,
            enable_perf_record=args.enable_perf_record if args else None,
            enable_perf_stat=args.enable_perf_stat if args else None,
            concurrency_levels=args.concurrency if args else None,
            index_types=args.index_types if args else None,
            num_runs=args.num_runs if args else None,
            execution_time=args.execution_time if args else None,
            arch=args.arch if args else None,
            dataset=args.dataset if args else None,
            top_k=args.top_k if args else None,
            result_dir=args.result_dir if args else None,
            db_name=args.db_name if args else None,
            support_perf_stat_g=getattr(args, 'support_perf_stat_g', None) if args else None
        )
        self.db_manager = DatabaseManager(self.config)
        self.setup_logging(level=logging.INFO)
        self.perf_monitor = PerformanceMonitor(
            self.config,
            self.config.result_dir / f"mpstat_{datetime.now(shanghai_tz).strftime('%Y%m%d_%H%M')}.csv",
            self.config.result_dir / f"smem_{datetime.now(shanghai_tz).strftime('%Y%m%d_%H%M')}.csv",
            enable_mpstat=self.config.enable_mpstat,
            enable_smem=self.config.enable_smem
        )
        self.query_executor = QueryExecutor(self.db_manager, self.config)
        # 传递全局聚合CSV与机器名给结果管理器
        aggregate_csv_path = Path(args.aggregate_csv) if args and getattr(args, 'aggregate_csv', None) else None
        machine_name = getattr(args, 'machine_name', None) if args else None
        self.result_manager = ResultManager(self.config, aggregate_csv=aggregate_csv_path, machine_name=machine_name)
        # self._setup_cgroup(args.cgroup_name if args else cgroup_name)

    def setup_logging(self, level=logging.DEBUG, log_file=None):
        log_file = log_file or self.config.result_dir / "logfile.log"
        os.makedirs(self.config.result_dir, exist_ok=True)
        logging.basicConfig(
            filename=log_file,
            level=level,
            format="%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            force=True
        )
        logging.info("Logging setup complete.")

    def run(self):
        logging.info("Starting search application...")
        self.config.result_dir.mkdir(parents=True, exist_ok=True)
        all_results = []
        self.perf_monitor.start()

        try:
            for index_type in self.config.index_types:
                logging.info(f"Testing {index_type} index...")
                self.db_manager.create_index(index_type)

                # 获取所有查询文件
                all_queries = self.query_executor._load_queries()

                # 先按数据集循环
                for file_name, queries in all_queries.items():
                    logging.info(f"Processing dataset {file_name} with {len(queries)} queries")

                    # 再按并发级别循环
                    for concurrency in self.config.concurrency_levels:
                        logging.info(f"Running with concurrency level: {concurrency}")

                        # 最后按运行次数循环
                        for run in range(self.config.total_runs):
                            run_number = run + 1
                            logging.info(f"Run {run_number}/{self.config.total_runs} for {index_type} index, {file_name} dataset, concurrency {concurrency}")

                            try:
                                # 执行单次查询
                                use_perf = True
                                result = self.query_executor._execute_file_queries(
                                    file_name, queries, index_type, concurrency, use_perf, run_number,
                                    enable_perf_stat=self.config.enable_perf_stat,
                                    enable_perf_record=self.config.enable_perf_record
                                )

                                # 获取性能数据
                                performance_data = self.perf_monitor.analyze_performance(
                                    result.get("start_time", 0),
                                    result.get("start_time", 0) + result.get("total_execution_time", 0)
                                )

                                # 更新结果
                                result.update({
                                    "run_number": run_number,
                                    "cpu_usage": performance_data["avg_total_cpu"],
                                    "memory_usage_uss": performance_data["mem_usage_uss"],
                                    "memory_usage_pss": performance_data["mem_usage_pss"],
                                    "memory_usage_rss": performance_data["mem_usage_rss"],
                                    "per_core_cpu": performance_data["avg_per_core"]
                                })

                                # 立即保存结果
                                self.result_manager.append_result(result)
                                all_results.append(result)

                            except Exception as e:
                                logging.error(f"Error during execution: {e}")
                                logging.error(traceback.format_exc())
                                # 确保所有perf进程都已终止
                                try:
                                    # 获取并终止perf进程
                                    if hasattr(self.query_executor, '_perf_process') and self.query_executor._perf_process:
                                        if hasattr(self.query_executor._perf_process, 'pid'):
                                            terminate_perf_process(self.query_executor._perf_process.pid, 'record')
                                    if hasattr(self.query_executor, '_strace_process') and self.query_executor._strace_process:
                                        if hasattr(self.query_executor._strace_process, 'pid'):
                                            terminate_perf_process(self.query_executor._strace_process.pid, 'trace')
                                    if hasattr(self.query_executor, '_perf_stat_process') and self.query_executor._perf_stat_process:
                                        if hasattr(self.query_executor._perf_stat_process, 'pid'):
                                            terminate_perf_process(self.query_executor._perf_stat_process.pid, 'stat')
                                except Exception as cleanup_error:
                                    logging.error(f"Error cleaning up perf processes: {cleanup_error}")
        except Exception as e:
            logging.error(f"Error in application run: {e}")
            logging.error(traceback.format_exc())
            raise
        finally:
            try:
                # 确保所有perf进程都已终止
                try:
                    # 获取并终止perf进程
                    if hasattr(self.query_executor, '_perf_process') and self.query_executor._perf_process:
                        if hasattr(self.query_executor._perf_process, 'pid'):
                            terminate_perf_process(self.query_executor._perf_process.pid, 'record')
                    if hasattr(self.query_executor, '_strace_process') and self.query_executor._strace_process:
                        if hasattr(self.query_executor._strace_process, 'pid'):
                            terminate_perf_process(self.query_executor._strace_process.pid, 'trace')
                    if hasattr(self.query_executor, '_perf_stat_process') and self.query_executor._perf_stat_process:
                        if hasattr(self.query_executor._perf_stat_process, 'pid'):
                            terminate_perf_process(self.query_executor._perf_stat_process.pid, 'stat')
                except Exception as cleanup_error:
                    logging.error(f"Error cleaning up perf processes in finally block: {cleanup_error}")

                self.perf_monitor.stop()
            except Exception as e:
                logging.error(f"Error stopping performance monitor: {e}")
            try:
                self.db_manager.close_pool()
            except Exception as e:
                logging.error(f"Error closing database pool: {e}")
            if all_results:
                logging.info("所有结果已在执行过程中通过append_result保存，无需重复保存。")

        logging.info("Search application completed successfully.")


# 解析命令行参数
def parse_args():
    parser = argparse.ArgumentParser(description="搜索性能测试脚本")

    # 基本配置参数
    parser.add_argument("--cgroup_name", type=str, default=cgroup_name,
                        help=f"控制组名称，默认：{cgroup_name}")
    parser.add_argument("--pg_user", type=str, default=PG_USER,
                        help=f"PostgreSQL用户名，默认：{PG_USER}")
    parser.add_argument("--pg_port", type=str, default=PG_PORT,
                        help=f"PostgreSQL端口，默认：{PG_PORT}")
    parser.add_argument("--pg_dir", type=str, default=PG_DIR,
                        help=f"PostgreSQL安装目录，默认：{PG_DIR}")
    parser.add_argument("--db_name", type=str, default="lab3",
                        help="数据库名（可覆盖默认），默认：lab3")
    parser.add_argument("--result_dir", type=str, default=None,
                        help="结果文件输出目录，默认位于脚本运行目录下的results/目录")

    # 测试配置参数
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2],
                        help="并发数列表，可指定多个值，例如: --concurrency 1 2 4 8，默认：[1, 2]")
    parser.add_argument("--index_types", type=str, nargs="+", default=["ivfflat"],
                        choices=["ivfflat", "hnsw"],
                        help="索引类型列表，可指定多个值，例如: --index_types ivfflat hnsw，默认：[ivfflat]")
    parser.add_argument("--num_runs", type=int, default=1,
                        help="每种配置的测试运行次数，默认：1")
    parser.add_argument("--execution_time", type=int, default=EXECUTION_TIME,
                        help=f"测试运行时间（秒），默认：{EXECUTION_TIME}")
    parser.add_argument("--arch", type=str, default=ARCH,
                        choices=["x86", "arm", "riscv"],
                        help=f"架构名，可选值：x86/arm/riscv，默认：{ARCH}")
    parser.add_argument("--dataset", type=str, default=DATASET,
                        choices=list(DATASET_TABLE_MAPPING.keys()),
                        help=f"数据集名称，可选值: {list(DATASET_TABLE_MAPPING.keys())}，默认：{DATASET}")
    parser.add_argument("--top_k", type=int, default=TOP_K,
                        help=f"Top-k返回数量，默认：{TOP_K}")

    # 性能监控选项
    parser.add_argument("--enable_mpstat", action="store_true", default=ENABLE_MPSTAT,
                        help=f"是否启用mpstat监控，默认：{'是' if ENABLE_MPSTAT else '否'}")
    parser.add_argument("--disable_mpstat", action="store_false", dest="enable_mpstat",
                        help="禁用mpstat监控")
    parser.add_argument("--enable_smem", action="store_true", default=ENABLE_SMEM,
                        help=f"是否启用smem监控，默认：{'是' if ENABLE_SMEM else '否'}")
    parser.add_argument("--disable_smem", action="store_false", dest="enable_smem",
                        help="禁用smem监控")
    parser.add_argument("--enable_perf_record", action="store_true", default=ENABLE_PERF_RECORD,
                        help=f"是否启用perf record记录，默认：{'是' if ENABLE_PERF_RECORD else '否'}")
    parser.add_argument("--disable_perf_record", action="store_false", dest="enable_perf_record",
                        help="禁用perf record记录")
    parser.add_argument("--enable_perf_stat", action="store_true", default=ENABLE_PERF_STAT,
                        help=f"是否启用perf stat记录，默认：{'是' if ENABLE_PERF_STAT else '否'}")
    parser.add_argument("--disable_perf_stat", action="store_false", dest="enable_perf_stat",
                        help="禁用perf stat记录")

    # 新增：perf stat -G参数支持选项
    perf_g_group = parser.add_mutually_exclusive_group()
    perf_g_group.add_argument("--support_perf_stat_g", action="store_true",
                             help="强制启用perf stat -G参数（适用于支持该参数的系统）")
    perf_g_group.add_argument("--no_support_perf_stat_g", action="store_true",
                             help="强制禁用perf stat -G参数，使用进程PID监控模式")

    # 全局聚合结果与机器名（可选）
    parser.add_argument("--aggregate_csv", type=str, default=None,
                        help="全局聚合CSV输出路径（可选），例如：/path/to/all_results.csv")
    parser.add_argument("--machine_name", type=str, default=None,
                        help="机器名（可选），写入聚合CSV以标识来源机器")

    return parser.parse_args()

# Entry Point
def main():
    args = parse_args()

    # 处理perf stat -G参数支持选项
    support_perf_stat_g = None
    if args.support_perf_stat_g:
        support_perf_stat_g = True
    elif args.no_support_perf_stat_g:
        support_perf_stat_g = False
    # 如果都没有指定，support_perf_stat_g保持None，Config.load_default会自动检测

    # 将support_perf_stat_g参数添加到args对象中，以便SearchApplication使用
    args.support_perf_stat_g = support_perf_stat_g

    app = SearchApplication(args)
    app.run()


if __name__ == "__main__":
    main()
    # 使用示例： python search_test.py --concurrency 1 4 8 16
    #                                 --index_types ivfflat hnsw
    #                                 --num_runs 3 --enable_perf_record
    #                                 --disable_smem --execution_time 120
    #                                 --arch riscv --dataset SIFT1M
