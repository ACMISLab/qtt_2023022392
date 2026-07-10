"""
LLM性能监控器模块

负责实时监控LLM调用的关键性能指标，包括成功率、响应时间、
Token使用量、错误分析等，提供性能报告和告警功能。
"""

import time
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, deque
from dataclasses import dataclass
import statistics
import logging

from .models import LLMRequest, LLMResponse
from shared.exceptions import LLMMonitorError


@dataclass
class PerformanceMetrics:
    """性能指标数据类"""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_response_time: float = 0.0
    total_tokens: int = 0
    requests_by_module: Dict[str, int] = None
    requests_by_type: Dict[str, int] = None
    response_times: List[float] = None
    errors: Dict[str, int] = None
    token_usage_by_model: Dict[str, int] = None
    
    def __post_init__(self):
        if self.requests_by_module is None:
            self.requests_by_module = defaultdict(int)
        if self.requests_by_type is None:
            self.requests_by_type = defaultdict(int)
        if self.response_times is None:
            self.response_times = []
        if self.errors is None:
            self.errors = defaultdict(int)
        if self.token_usage_by_model is None:
            self.token_usage_by_model = defaultdict(int)


@dataclass
class AlertThreshold:
    """告警阈值配置"""
    success_rate_min: float = 95.0  # 最低成功率
    avg_response_time_max: float = 10.0  # 最大平均响应时间
    error_rate_max: float = 5.0  # 最大错误率
    token_usage_max: int = 100000  # 单日最大Token使用量


class PerformanceMonitor:
    """LLM性能监控器"""
    
    def __init__(self, config_manager=None):
        """初始化性能监控器"""
        self.logger = logging.getLogger(__name__)
        
        # 配置 - 使用默认配置作为基础，避免 None 值
        default_config = {
            'enable': True,
            'report_interval': 3600,
            'alert_thresholds': {
                'success_rate': 95.0,
                'avg_response_time': 10.0
            }
        }
        
        if config_manager:
            perf_config = config_manager.get_config('llm.performance')
            if perf_config:
                # 合并配置，优先使用用户配置
                self.config = {**default_config, **perf_config}
                # 确保 alert_thresholds 也正确合并
                if 'alert_thresholds' in perf_config:
                    self.config['alert_thresholds'] = {
                        **default_config['alert_thresholds'],
                        **perf_config['alert_thresholds']
                    }
            else:
                # 配置不存在时使用默认配置
                self.config = default_config
                self.logger.warning("LLM性能监控配置未找到，使用默认配置")
        else:
            self.config = default_config
        
        # 性能指标
        self.metrics = PerformanceMetrics()
        
        # 时间窗口数据（用于计算移动平均）
        self.window_size = 100  # 保留最近100次请求的详细数据
        self.recent_requests = deque(maxlen=self.window_size)
        
        # 分时段统计（每小时统计）
        self.hourly_stats = defaultdict(lambda: PerformanceMetrics())
        
        # 告警配置
        self.alert_thresholds = AlertThreshold(
            success_rate_min=self.config.get('alert_thresholds', {}).get('success_rate', 95.0),
            avg_response_time_max=self.config.get('alert_thresholds', {}).get('avg_response_time', 10.0)
        )
        
        # 告警状态
        self.alerts_triggered = []
        self.last_alert_time = {}
        
        # 锁机制（线程安全）
        self._lock = threading.RLock()
        
        # 性能报告定时器
        self.report_timer: Optional[threading.Timer] = None
        self._setup_report_timer()
    
    def shutdown(self):
        """关闭性能监控器，取消定时器"""
        if self.report_timer:
            self.report_timer.cancel()
            self.report_timer = None
            self.logger.info("性能监控器定时报告已关闭。")
    
    def record_success(self, request: LLMRequest, response: LLMResponse):
        """记录成功请求"""
        if not self.config.get('enable', True):
            return
            
        with self._lock:
            try:
                # 更新基本指标
                self.metrics.total_requests += 1
                self.metrics.successful_requests += 1
                self.metrics.total_response_time += response.response_time
                
                # Token使用统计
                total_tokens = response.usage.get('total_tokens', 0)
                self.metrics.total_tokens += total_tokens
                self.metrics.token_usage_by_model[request.model] += total_tokens
                
                # 模块和类型统计
                self.metrics.requests_by_module[request.source_module] += 1
                self.metrics.requests_by_type[request.request_type] += 1
                
                # 响应时间记录
                self.metrics.response_times.append(response.response_time)
                
                # 记录到时间窗口
                self.recent_requests.append({
                    'timestamp': response.timestamp,
                    'success': True,
                    'response_time': response.response_time,
                    'tokens': total_tokens,
                    'source_module': request.source_module,
                    'request_type': request.request_type,
                    'model': request.model
                })
                
                # 分时段统计
                hour_key = response.timestamp.strftime('%Y-%m-%d-%H')
                hourly_metric = self.hourly_stats[hour_key]
                hourly_metric.total_requests += 1
                hourly_metric.successful_requests += 1
                hourly_metric.total_response_time += response.response_time
                hourly_metric.total_tokens += total_tokens
                hourly_metric.requests_by_module[request.source_module] += 1
                hourly_metric.requests_by_type[request.request_type] += 1
                hourly_metric.response_times.append(response.response_time)
                
                # 检查告警条件
                self._check_alerts()
                
            except Exception as e:
                self.logger.error(f"记录成功请求失败: {e}")
    
    def record_failure(self, request: LLMRequest, error: Exception):
        """记录失败请求"""
        if not self.config.get('enable', True):
            return
            
        with self._lock:
            try:
                # 更新基本指标
                self.metrics.total_requests += 1
                self.metrics.failed_requests += 1
                
                # 模块和类型统计
                self.metrics.requests_by_module[request.source_module] += 1
                self.metrics.requests_by_type[request.request_type] += 1
                
                # 错误统计
                error_type = type(error).__name__
                self.metrics.errors[error_type] += 1
                
                # 记录到时间窗口
                self.recent_requests.append({
                    'timestamp': datetime.now(),
                    'success': False,
                    'response_time': 0.0,
                    'tokens': 0,
                    'source_module': request.source_module,
                    'request_type': request.request_type,
                    'model': request.model,
                    'error': error_type
                })
                
                # 分时段统计
                hour_key = datetime.now().strftime('%Y-%m-%d-%H')
                hourly_metric = self.hourly_stats[hour_key]
                hourly_metric.total_requests += 1
                hourly_metric.failed_requests += 1
                hourly_metric.requests_by_module[request.source_module] += 1
                hourly_metric.requests_by_type[request.request_type] += 1
                hourly_metric.errors[error_type] += 1
                
                # 检查告警条件
                self._check_alerts()
                
            except Exception as e:
                self.logger.error(f"记录失败请求失败: {e}")
    
    def get_performance_report(self) -> Dict:
        """获取性能报告"""
        with self._lock:
            try:
                if self.metrics.total_requests == 0:
                    return {'message': '暂无请求记录'}
                
                # 计算基本指标
                success_rate = (self.metrics.successful_requests / self.metrics.total_requests * 100)
                avg_response_time = (self.metrics.total_response_time / self.metrics.successful_requests) if self.metrics.successful_requests > 0 else 0
                
                # 计算响应时间统计
                response_time_stats = self._calculate_response_time_stats()
                
                # 计算移动平均（最近窗口数据）
                recent_stats = self._calculate_recent_stats()
                
                # Token使用分析
                token_analysis = self._analyze_token_usage()
                
                return {
                    'summary': {
                        'total_requests': self.metrics.total_requests,
                        'success_rate': f"{success_rate:.2f}%",
                        'error_rate': f"{(self.metrics.failed_requests / self.metrics.total_requests * 100):.2f}%",
                        'average_response_time': f"{avg_response_time:.3f}s",
                        'total_tokens_used': self.metrics.total_tokens,
                        'report_timestamp': datetime.now().isoformat()
                    },
                    'breakdown': {
                        'by_module': dict(self.metrics.requests_by_module),
                        'by_type': dict(self.metrics.requests_by_type),
                        'by_model_tokens': dict(self.metrics.token_usage_by_model),
                        'errors': dict(self.metrics.errors)
                    },
                    'performance_stats': response_time_stats,
                    'recent_performance': recent_stats,
                    'token_analysis': token_analysis,
                    'alerts': {
                        'active_alerts': self.alerts_triggered,
                        'thresholds': {
                            'success_rate_min': f"{self.alert_thresholds.success_rate_min}%",
                            'avg_response_time_max': f"{self.alert_thresholds.avg_response_time_max}s"
                        }
                    }
                }
                
            except Exception as e:
                self.logger.error(f"生成性能报告失败: {e}")
                return {'error': f"性能报告生成失败: {e}"}
    
    def _calculate_response_time_stats(self) -> Dict:
        """计算响应时间统计"""
        if not self.metrics.response_times:
            return {
                'min_response_time': 0,
                'max_response_time': 0,
                'median_response_time': 0,
                'p95_response_time': 0,
                'p99_response_time': 0
            }
        
        sorted_times = sorted(self.metrics.response_times)
        
        return {
            'min_response_time': f"{min(sorted_times):.3f}s",
            'max_response_time': f"{max(sorted_times):.3f}s",
            'median_response_time': f"{statistics.median(sorted_times):.3f}s",
            'p95_response_time': f"{self._percentile(sorted_times, 95):.3f}s",
            'p99_response_time': f"{self._percentile(sorted_times, 99):.3f}s"
        }
    
    def _calculate_recent_stats(self) -> Dict:
        """计算最近窗口的统计数据"""
        if not self.recent_requests:
            return {'message': '暂无最近请求数据'}
        
        recent_data = list(self.recent_requests)
        total_recent = len(recent_data)
        successful_recent = sum(1 for req in recent_data if req['success'])
        
        recent_response_times = [req['response_time'] for req in recent_data if req['success']]
        avg_recent_response_time = statistics.mean(recent_response_times) if recent_response_times else 0
        
        return {
            'window_size': total_recent,
            'recent_success_rate': f"{(successful_recent / total_recent * 100):.2f}%",
            'recent_avg_response_time': f"{avg_recent_response_time:.3f}s",
            'recent_total_tokens': sum(req['tokens'] for req in recent_data),
            'time_range': f"最近 {total_recent} 次请求"
        }
    
    def _analyze_token_usage(self) -> Dict:
        """分析Token使用情况"""
        if self.metrics.total_tokens == 0:
            return {'message': '暂无Token使用数据'}
        
        # 计算平均每次请求的Token使用
        avg_tokens_per_request = self.metrics.total_tokens / self.metrics.successful_requests if self.metrics.successful_requests > 0 else 0
        
        # 按模型分析
        model_analysis = {}
        for model, tokens in self.metrics.token_usage_by_model.items():
            model_analysis[model] = {
                'total_tokens': tokens,
                'percentage': f"{(tokens / self.metrics.total_tokens * 100):.2f}%"
            }
        
        return {
            'total_tokens': self.metrics.total_tokens,
            'avg_tokens_per_request': f"{avg_tokens_per_request:.1f}",
            'by_model': model_analysis,
            'estimated_cost': self._estimate_cost()
        }
    
    def _estimate_cost(self) -> str:
        """估算使用成本（基于GPT-4定价）"""
        try:
            # 假设GPT-4定价：输入$0.03/1K tokens，输出$0.06/1K tokens
            # 简化计算：假设输入输出比例1:1
            estimated_cost = self.metrics.total_tokens * 0.045 / 1000  # 平均价格
            return f"约 ${estimated_cost:.4f}"
        except:
            return "无法估算"
    
    def _percentile(self, data: List[float], percentile: int) -> float:
        """计算百分位数"""
        if not data:
            return 0.0
        
        k = (len(data) - 1) * percentile / 100
        f = int(k)
        c = k - f
        
        if f == len(data) - 1:
            return data[f]
        
        return data[f] * (1 - c) + data[f + 1] * c
    
    def _check_alerts(self):
        """检查告警条件"""
        try:
            current_time = datetime.now()
            
            # 检查成功率告警
            if self.metrics.total_requests >= 10:  # 至少10次请求才检查
                success_rate = self.metrics.successful_requests / self.metrics.total_requests * 100
                if success_rate < self.alert_thresholds.success_rate_min:
                    self._trigger_alert('success_rate', f"成功率过低: {success_rate:.2f}%")
            
            # 检查平均响应时间告警
            if self.metrics.successful_requests > 0:
                avg_response_time = self.metrics.total_response_time / self.metrics.successful_requests
                if avg_response_time > self.alert_thresholds.avg_response_time_max:
                    self._trigger_alert('response_time', f"平均响应时间过长: {avg_response_time:.3f}s")
            
            # 检查错误率告警
            if self.metrics.total_requests >= 10:
                error_rate = self.metrics.failed_requests / self.metrics.total_requests * 100
                if error_rate > self.alert_thresholds.error_rate_max:
                    self._trigger_alert('error_rate', f"错误率过高: {error_rate:.2f}%")
                    
        except Exception as e:
            self.logger.error(f"告警检查失败: {e}")
    
    def _trigger_alert(self, alert_type: str, message: str):
        """触发告警"""
        current_time = datetime.now()
        
        # 防止重复告警（5分钟内不重复同类告警）
        if alert_type in self.last_alert_time:
            if current_time - self.last_alert_time[alert_type] < timedelta(minutes=5):
                return
        
        alert = {
            'type': alert_type,
            'message': message,
            'timestamp': current_time.isoformat(),
            'severity': 'warning'
        }
        
        self.alerts_triggered.append(alert)
        self.last_alert_time[alert_type] = current_time
        
        # 保持告警列表不超过100条
        if len(self.alerts_triggered) > 100:
            self.alerts_triggered = self.alerts_triggered[-100:]
        
        self.logger.warning(f"性能告警: {message}")
    
    def get_hourly_stats(self, hours_back: int = 24) -> Dict:
        """获取分时段统计"""
        with self._lock:
            try:
                current_time = datetime.now()
                stats_data = []
                
                for i in range(hours_back):
                    hour_time = current_time - timedelta(hours=i)
                    hour_key = hour_time.strftime('%Y-%m-%d-%H')
                    
                    if hour_key in self.hourly_stats:
                        metric = self.hourly_stats[hour_key]
                        success_rate = (metric.successful_requests / metric.total_requests * 100) if metric.total_requests > 0 else 0
                        avg_response_time = (metric.total_response_time / metric.successful_requests) if metric.successful_requests > 0 else 0
                        
                        stats_data.append({
                            'hour': hour_time.strftime('%Y-%m-%d %H:00'),
                            'total_requests': metric.total_requests,
                            'success_rate': f"{success_rate:.2f}%",
                            'avg_response_time': f"{avg_response_time:.3f}s",
                            'total_tokens': metric.total_tokens,
                            'errors': dict(metric.errors)
                        })
                    else:
                        stats_data.append({
                            'hour': hour_time.strftime('%Y-%m-%d %H:00'),
                            'total_requests': 0,
                            'success_rate': "0.00%",
                            'avg_response_time': "0.000s",
                            'total_tokens': 0,
                            'errors': {}
                        })
                
                return {
                    'time_range': f"最近 {hours_back} 小时",
                    'data': list(reversed(stats_data))  # 按时间正序排列
                }
                
            except Exception as e:
                self.logger.error(f"获取分时段统计失败: {e}")
                return {'error': f"分时段统计获取失败: {e}"}
    
    def reset_metrics(self):
        """重置性能指标"""
        with self._lock:
            self.metrics = PerformanceMetrics()
            self.recent_requests.clear()
            self.alerts_triggered.clear()
            self.last_alert_time.clear()
            self.logger.info("性能指标已重置")
    
    def _setup_report_timer(self):
        """设置定时报告"""
        def generate_periodic_report():
            try:
                if self.config.get('enable', True):
                    report = self.get_performance_report()
                    self.logger.info(f"定时性能报告: {report['summary']}")
            except Exception as e:
                self.logger.error(f"定时性能报告生成失败: {e}")
            
            # 设置下一次报告
            self.report_timer = threading.Timer(
                self.config.get('report_interval', 3600),
                generate_periodic_report
            )
            self.report_timer.start()
        
        # 启动定时报告
        if self.config.get('enable', True) and self.report_timer is None:
            self.report_timer = threading.Timer(
                self.config.get('report_interval', 3600),
                generate_periodic_report
            )
            self.report_timer.start()
    
    def export_metrics(self, output_path: str) -> bool:
        """导出性能指标"""
        try:
            import json
            from pathlib import Path
            
            with self._lock:
                export_data = {
                    'export_timestamp': datetime.now().isoformat(),
                    'metrics': {
                        'total_requests': self.metrics.total_requests,
                        'successful_requests': self.metrics.successful_requests,
                        'failed_requests': self.metrics.failed_requests,
                        'total_response_time': self.metrics.total_response_time,
                        'total_tokens': self.metrics.total_tokens,
                        'requests_by_module': dict(self.metrics.requests_by_module),
                        'requests_by_type': dict(self.metrics.requests_by_type),
                        'response_times': self.metrics.response_times,
                        'errors': dict(self.metrics.errors),
                        'token_usage_by_model': dict(self.metrics.token_usage_by_model)
                    },
                    'recent_requests': list(self.recent_requests),
                    'hourly_stats': {k: {
                        'total_requests': v.total_requests,
                        'successful_requests': v.successful_requests,
                        'failed_requests': v.failed_requests,
                        'total_response_time': v.total_response_time,
                        'total_tokens': v.total_tokens
                    } for k, v in self.hourly_stats.items()},
                    'alerts': self.alerts_triggered,
                    'performance_report': self.get_performance_report()
                }
            
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"性能指标已导出到: {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"导出性能指标失败: {e}")
            return False