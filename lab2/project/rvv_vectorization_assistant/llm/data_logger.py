"""
LLM数据记录器模块

负责记录所有LLM调用的详细数据，包括请求、响应、性能指标等，
支持文件保存、数据库存储和统计分析。
"""

import json
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from collections import defaultdict
import logging

from .models import LLMRequest, LLMResponse, LLMLogEntry
from .directory_manager import LLMDirectoryManager
from shared.exceptions import LLMDataError


class LLMDataLogger:
    """LLM数据记录器 - 记录所有LLM调用数据"""
    
    def __init__(self, config_manager, directory_manager: LLMDirectoryManager):
        """初始化数据记录器"""
        # 设置日志记录器
        self.logger = logging.getLogger(__name__)
        self.directory_manager = directory_manager
        
        # 配置 - 使用默认配置作为基础，避免 None 值
        default_config = {
            'enable': False,  # 默认禁用数据记录
            'log_dir': 'logs/llm_data',
            'save_to_file': True,
            'save_content': True,
            'date_based_folders': True,
            'database': {
                'enable': False,
                'type': 'sqlite',
                'connection_string': 'llm_logs.db'
            },
            'retention': {
                'auto_cleanup': False,
                'max_days': 30
            }
        }
        
        data_logging_config = config_manager.get_config('llm.data_logging')
        if data_logging_config:
            # 合并配置，优先使用用户配置
            self.config = {**default_config, **data_logging_config}
            # 确保嵌套配置也正确合并
            if 'database' in data_logging_config:
                self.config['database'] = {**default_config['database'], **data_logging_config['database']}
            if 'retention' in data_logging_config:
                self.config['retention'] = {**default_config['retention'], **data_logging_config['retention']}
        else:
            # 配置不存在时使用默认配置
            self.config = default_config
            self.logger.warning("LLM数据记录配置未找到，使用默认配置（已禁用）")
        
        # 使用目录管理器设置日志目录
        self.log_dir = self.directory_manager.get_log_directory()
        
        # 数据库连接（可选）
        self.db_enabled = self.config.get('database', {}).get('enable', False)
        if self.db_enabled:
            self._init_database()
        
        # 数据保留策略
        if self.config.get('retention', {}).get('auto_cleanup', False):
            self._cleanup_old_logs()
    
    def log_request_start(self, request: LLMRequest):
        """记录请求开始"""
        if not self.config.get('enable', False):
            return
            
        try:
            log_entry = LLMLogEntry(
                request_id=request.request_id,
                timestamp=request.timestamp,
                source_module=request.source_module,
                request_type=request.request_type,
                model=request.model,
                prompt_length=len(request.prompt),
                response_length=0,
                response_time=0.0,
                token_usage={},
                success=False,
                error_message=None,
                request_content=request.prompt if self.config.get('save_content', True) else "",
                response_content="",
                context_info=request.context
            )
            
            # 保存到文件
            if self.config.get('save_to_file', True):
                self._save_to_file(log_entry, 'request')
                
            # 保存到数据库
            if self.db_enabled:
                self._save_to_database(log_entry, 'request')
                
        except Exception as e:
            self.logger.error(f"记录请求开始失败: {e}")
    
    def log_response(self, request: LLMRequest, response: LLMResponse, success: bool):
        """记录响应结果"""
        if not self.config.get('enable', False):
            return
            
        try:
            log_entry = LLMLogEntry(
                request_id=request.request_id,
                timestamp=response.timestamp,
                source_module=request.source_module,
                request_type=request.request_type,
                model=request.model,
                prompt_length=len(request.prompt),
                response_length=len(response.content),
                response_time=response.response_time,
                token_usage=response.usage,
                success=success,
                error_message=response.error,
                request_content=request.prompt if self.config.get('save_content', True) else "",
                response_content=response.content if self.config.get('save_content', True) else "",
                context_info=request.context
            )
            
            # 保存到文件
            if self.config.get('save_to_file', True):
                self._save_to_file(log_entry, 'response')
                
            # 保存到数据库
            if self.db_enabled:
                self._save_to_database(log_entry, 'response')
                
        except Exception as e:
            self.logger.error(f"记录响应结果失败: {e}")
    
    def _save_to_file(self, log_entry: LLMLogEntry, log_type: str):
        """保存到文件"""
        try:
            # 使用目录管理器保存日志
            if log_type == 'request':
                self.directory_manager.save_request_log(log_entry)
            elif log_type == 'response':
                self.directory_manager.save_response_log(log_entry)
                
        except Exception as e:
            self.logger.error(f"保存日志到文件失败: {e}")
            raise LLMDataError(f"文件保存失败: {e}")
    
    def _init_database(self):
        """初始化数据库"""
        try:
            db_config = self.config.get('database', {})
            db_type = db_config.get('type', 'sqlite')
            
            if db_type == 'sqlite':
                self.db_path = Path(self.log_dir) / db_config.get('connection_string', 'llm_logs.db')
                self._create_sqlite_tables()
            else:
                self.logger.warning(f"不支持的数据库类型: {db_type}")
                self.db_enabled = False
                
        except Exception as e:
            self.logger.error(f"数据库初始化失败: {e}")
            self.db_enabled = False
    
    def _create_sqlite_tables(self):
        """创建SQLite表结构"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS llm_logs (
                        request_id TEXT PRIMARY KEY,
                        timestamp TEXT,
                        source_module TEXT,
                        request_type TEXT,
                        model TEXT,
                        prompt_length INTEGER,
                        response_length INTEGER,
                        response_time REAL,
                        token_usage TEXT,
                        success BOOLEAN,
                        error_message TEXT,
                        request_content TEXT,
                        response_content TEXT,
                        context_info TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                ''')
                
                # 创建索引
                cursor.execute('''
                    CREATE INDEX IF NOT EXISTS idx_timestamp ON llm_logs(timestamp)
                ''')
                cursor.execute('''
                    CREATE INDEX IF NOT EXISTS idx_source_module ON llm_logs(source_module)
                ''')
                cursor.execute('''
                    CREATE INDEX IF NOT EXISTS idx_request_type ON llm_logs(request_type)
                ''')
                
                conn.commit()
                
        except Exception as e:
            self.logger.error(f"创建数据库表失败: {e}")
            raise LLMDataError(f"数据库表创建失败: {e}")
    
    def _save_to_database(self, log_entry: LLMLogEntry, log_type: str):
        """保存到数据库"""
        if not self.db_enabled:
            return
            
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO llm_logs 
                    (request_id, timestamp, source_module, request_type, model,
                     prompt_length, response_length, response_time, token_usage,
                     success, error_message, request_content, response_content, context_info)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    log_entry.request_id,
                    log_entry.timestamp.isoformat(),
                    log_entry.source_module,
                    log_entry.request_type,
                    log_entry.model,
                    log_entry.prompt_length,
                    log_entry.response_length,
                    log_entry.response_time,
                    json.dumps(log_entry.token_usage),
                    log_entry.success,
                    log_entry.error_message,
                    log_entry.request_content if self.config.get('save_content', True) else "",
                    log_entry.response_content if self.config.get('save_content', True) else "",
                    json.dumps(log_entry.context_info)
                ))
                conn.commit()
                
        except Exception as e:
            self.logger.error(f"保存日志到数据库失败: {e}")
    
    def get_statistics(self, time_range: str = '24h', source_module: Optional[str] = None) -> Dict:
        """获取统计信息"""
        try:
            # 解析时间范围
            if time_range == '24h':
                start_time = datetime.now() - timedelta(hours=24)
            elif time_range == '7d':
                start_time = datetime.now() - timedelta(days=7)
            elif time_range == '30d':
                start_time = datetime.now() - timedelta(days=30)
            else:
                start_time = datetime.now() - timedelta(hours=24)
            
            # 从数据库获取统计
            if self.db_enabled:
                return self._get_db_statistics(start_time, source_module)
            else:
                return self._get_file_statistics(start_time, source_module)
                
        except Exception as e:
            self.logger.error(f"获取统计信息失败: {e}")
            return {
                'error': f"统计信息获取失败: {e}",
                'total_requests': 0,
                'success_rate': 0.0,
                'average_response_time': 0.0
            }
    
    def _get_db_statistics(self, start_time: datetime, source_module: Optional[str] = None) -> Dict:
        """从数据库获取统计信息"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # 构建查询条件
                where_clause = "WHERE timestamp >= ?"
                params = [start_time.isoformat()]
                
                if source_module:
                    where_clause += " AND source_module = ?"
                    params.append(source_module)
                
                # 基本统计
                cursor.execute(f'''
                    SELECT 
                        COUNT(*) as total_requests,
                        SUM(success) as successful_requests,
                        AVG(response_time) as avg_response_time,
                        SUM(CASE WHEN token_usage != '' THEN 
                            json_extract(token_usage, '$.total_tokens') ELSE 0 END) as total_tokens
                    FROM llm_logs {where_clause}
                ''', params)
                
                basic_stats = cursor.fetchone()
                
                # 按模块统计
                cursor.execute(f'''
                    SELECT source_module, COUNT(*) 
                    FROM llm_logs {where_clause}
                    GROUP BY source_module
                ''', params)
                
                module_stats = dict(cursor.fetchall())
                
                # 按请求类型统计
                cursor.execute(f'''
                    SELECT request_type, COUNT(*) 
                    FROM llm_logs {where_clause}
                    GROUP BY request_type
                ''', params)
                
                type_stats = dict(cursor.fetchall())
                
                # 错误统计
                cursor.execute(f'''
                    SELECT error_message, COUNT(*) 
                    FROM llm_logs {where_clause} AND success = 0
                    GROUP BY error_message
                ''', params)
                
                error_stats = dict(cursor.fetchall())
                
                total_requests = basic_stats[0] or 0
                successful_requests = basic_stats[1] or 0
                
                return {
                    'total_requests': total_requests,
                    'success_rate': (successful_requests / total_requests * 100) if total_requests > 0 else 0.0,
                    'average_response_time': basic_stats[2] or 0.0,
                    'total_tokens': basic_stats[3] or 0,
                    'requests_by_module': module_stats,
                    'requests_by_type': type_stats,
                    'error_summary': error_stats
                }
                
        except Exception as e:
            self.logger.error(f"数据库统计查询失败: {e}")
            return {'error': f"数据库查询失败: {e}"}
    
    def _get_file_statistics(self, start_time: datetime, source_module: Optional[str] = None) -> Dict:
        """从文件获取统计信息"""
        stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'total_response_time': 0.0,
            'total_tokens': 0,
            'requests_by_module': defaultdict(int),
            'requests_by_type': defaultdict(int),
            'error_summary': defaultdict(int)
        }
        
        try:
            # 遍历日志文件
            for log_file in self.log_dir.rglob('*_response.json'):
                try:
                    with open(log_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # 检查时间范围
                    log_time = datetime.fromisoformat(data['timestamp'])
                    if log_time < start_time:
                        continue
                    
                    # 检查模块过滤
                    if source_module and data['source_module'] != source_module:
                        continue
                    
                    # 更新统计
                    stats['total_requests'] += 1
                    if data['success']:
                        stats['successful_requests'] += 1
                    
                    stats['total_response_time'] += data.get('response_time', 0.0)
                    stats['total_tokens'] += data.get('token_usage', {}).get('total_tokens', 0)
                    stats['requests_by_module'][data['source_module']] += 1
                    stats['requests_by_type'][data['request_type']] += 1
                    
                    if not data['success'] and data.get('error_message'):
                        stats['error_summary'][data['error_message']] += 1
                        
                except Exception as e:
                    self.logger.debug(f"解析日志文件失败 {log_file}: {e}")
                    continue
            
            # 计算成功率和平均响应时间
            success_rate = (stats['successful_requests'] / stats['total_requests'] * 100) if stats['total_requests'] > 0 else 0.0
            avg_response_time = (stats['total_response_time'] / stats['successful_requests']) if stats['successful_requests'] > 0 else 0.0
            
            return {
                'total_requests': stats['total_requests'],
                'success_rate': success_rate,
                'average_response_time': avg_response_time,
                'total_tokens': stats['total_tokens'],
                'requests_by_module': dict(stats['requests_by_module']),
                'requests_by_type': dict(stats['requests_by_type']),
                'error_summary': dict(stats['error_summary'])
            }
            
        except Exception as e:
            self.logger.error(f"文件统计分析失败: {e}")
            return {'error': f"文件分析失败: {e}"}
    
    def _cleanup_old_logs(self):
        """清理过期日志"""
        try:
            retention_config = self.config.get('retention', {})
            retention_days = retention_config.get('days', 30)
            cutoff_date = datetime.now() - timedelta(days=retention_days)
            
            # 清理文件
            if self.config.get('save_to_file', True):
                self._cleanup_old_files(cutoff_date)
            
            # 清理数据库
            if self.db_enabled:
                self._cleanup_old_db_records(cutoff_date)
                
        except Exception as e:
            self.logger.error(f"清理过期日志失败: {e}")
    
    def _cleanup_old_files(self, cutoff_date: datetime):
        """清理过期的日志文件"""
        try:
            # 计算保留天数
            retention_config = self.config.get('retention', {})
            retention_days = retention_config.get('days', 30)
            
            # 传递天数而不是datetime对象
            deleted_count = self.directory_manager.cleanup_old_logs(retention_days)
            if deleted_count > 0:
                self.logger.info(f"清理了 {deleted_count} 个过期日志文件")
        except Exception as e:
            self.logger.error(f"清理过期文件失败: {e}")
    
    def _cleanup_old_db_records(self, cutoff_date: datetime):
        """清理过期的数据库记录"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    DELETE FROM llm_logs WHERE timestamp < ?
                ''', (cutoff_date.isoformat(),))
                
                deleted_count = cursor.rowcount
                conn.commit()
                
                if deleted_count > 0:
                    self.logger.info(f"清理了 {deleted_count} 条过期数据库记录")
                    
        except Exception as e:
            self.logger.error(f"清理数据库记录失败: {e}")
    
    def export_data(self, output_path: str, format: str = 'json', time_range: str = '30d') -> bool:
        """导出数据"""
        try:
            # 解析时间范围
            if time_range == '24h':
                start_time = datetime.now() - timedelta(hours=24)
            elif time_range == '7d':
                start_time = datetime.now() - timedelta(days=7)
            elif time_range == '30d':
                start_time = datetime.now() - timedelta(days=30)
            else:
                start_time = datetime.now() - timedelta(days=30)
            
            # 使用目录管理器导出数据
            success = self.directory_manager.export_logs(
                output_path, 
                format=format, 
                start_time=start_time,
                db_enabled=self.db_enabled,
                db_path=self.db_path if self.db_enabled else None
            )
            
            if success:
                self.logger.info(f"成功导出数据到 {output_path}")
            else:
                self.logger.error(f"数据导出失败")
                
            return success
            
        except Exception as e:
            self.logger.error(f"数据导出失败: {e}")
            return False