"""
LLM模块专用目录管理器

提供LLM模块特有的目录操作功能，包括：
- 日志目录管理（按日期和模块分组）
- 请求/响应日志保存
- 数据库文件管理
- 日志导出功能
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Union
from datetime import datetime

# 导入基础目录管理器
from shared.directory_manager import BaseDirectoryManager
from .models import LLMLogEntry


class LLMDirectoryManager(BaseDirectoryManager):
    """LLM模块专用目录管理器"""
    
    def __init__(self, config_manager, module_name: str = "llm"):
        """
        初始化LLM目录管理器
        
        Args:
            config_manager: 配置管理器实例
            module_name: 模块名称
        """
        super().__init__(config_manager, module_name)
        
        # 获取LLM特定配置
        self.llm_config = self.config_manager.get_config('llm') or {}
        self.data_logging_config = self.llm_config.get('data_logging', {})
        
        # 设置日志目录
        self.log_dir = self.get_module_directory('log_dir')
        
        # 确保日志目录存在
        self.ensure_directory(self.log_dir)
        
        self.logger.info(f"LLM目录管理器初始化完成，日志目录: {self.log_dir}")
    
    def get_log_directory(self, date_str: str = None, module_name: str = None) -> Path:
        """
        获取日志目录（按日期和模块分组）
        
        Args:
            date_str: 日期字符串，格式为YYYY-MM-DD，默认为今天
            module_name: 模块名称，默认为当前模块
            
        Returns:
            Path: 日志目录路径
        """
        if date_str is None:
            date_str = datetime.now().strftime('%Y-%m-%d')
        
        if module_name is None:
            module_name = self.module_name
        
        # 根据配置决定是否使用基于日期的文件夹
        if self.data_logging_config.get('date_based_folders', True):
            log_dir = self.log_dir / date_str / module_name
        else:
            log_dir = self.log_dir / module_name
        
        # 确保目录存在
        self.ensure_directory(log_dir)
        
        return log_dir
    
    def save_request_log(self, log_entry: LLMLogEntry) -> Path:
        """
        保存请求日志文件
        
        Args:
            log_entry: LLM日志条目
            
        Returns:
            Path: 保存的文件路径
        """
        # 获取日志目录
        date_str = log_entry.timestamp.strftime('%Y-%m-%d')
        log_dir = self.get_log_directory(date_str, log_entry.source_module)
        
        # 生成文件名
        filename = f"{log_entry.request_type}_{log_entry.request_id}_request.json"
        
        # 准备保存数据
        save_data = self._prepare_log_data(log_entry, include_response=False)
        
        # 直接保存到日志目录
        file_path = log_dir / filename
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False, default=str)
            self.logger.debug(f"保存请求日志文件: {file_path}")
            return file_path
        except Exception as e:
            self.logger.error(f"保存请求日志文件失败: {file_path}, 错误: {e}")
            raise
    
    def save_response_log(self, log_entry: LLMLogEntry) -> Path:
        """
        保存响应日志文件
        
        Args:
            log_entry: LLM日志条目
            
        Returns:
            Path: 保存的文件路径
        """
        # 获取日志目录
        date_str = log_entry.timestamp.strftime('%Y-%m-%d')
        log_dir = self.get_log_directory(date_str, log_entry.source_module)
        
        # 生成文件名
        filename = f"{log_entry.request_type}_{log_entry.request_id}_response.json"
        
        # 准备保存数据
        save_data = self._prepare_log_data(log_entry, include_response=True)
        
        # 直接保存到日志目录
        file_path = log_dir / filename
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False, default=str)
            self.logger.debug(f"保存响应日志文件: {file_path}")
            return file_path
        except Exception as e:
            self.logger.error(f"保存响应日志文件失败: {file_path}, 错误: {e}")
            raise
    
    def get_database_path(self) -> Path:
        """
        获取数据库文件路径
        
        Returns:
            Path: 数据库文件路径
        """
        db_config = self.data_logging_config.get('database', {})
        db_filename = db_config.get('connection_string', 'llm_logs.db')
        
        return self.log_dir / db_filename
    
    def export_logs_to_file(self, output_path: str, filters: dict = None) -> Path:
        """
        导出日志到文件
        
        Args:
            output_path: 输出文件路径
            filters: 过滤条件字典
            
        Returns:
            Path: 导出文件路径
        """
        # 如果是相对路径，相对于日志目录
        if not Path(output_path).is_absolute():
            output_path = self.log_dir / output_path
        else:
            output_path = Path(output_path)
        
        # 确保输出目录存在
        self.ensure_directory(output_path.parent)
        
        # 收集所有日志文件
        all_logs = []
        
        for log_file in self.log_dir.rglob('*.json'):
            try:
                with open(log_file, 'r', encoding='utf-8') as f:
                    log_data = json.load(f)
                
                # 应用过滤条件
                if self._matches_filters(log_data, filters):
                    all_logs.append(log_data)
                    
            except Exception as e:
                self.logger.warning(f"读取日志文件失败: {log_file}, 错误: {e}")
        
        # 按时间戳排序
        all_logs.sort(key=lambda x: x.get('timestamp', ''))
        
        # 导出到文件
        export_data = {
            'export_time': datetime.now().isoformat(),
            'total_logs': len(all_logs),
            'filters': filters or {},
            'logs': all_logs
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"导出 {len(all_logs)} 条日志到: {output_path}")
        return output_path
    
    def cleanup_old_logs(self, max_age_days: int = None) -> int:
        """
        清理过期日志文件

        Args:
            max_age_days: 最大保留天数，默认从配置获取

        Returns:
            int: 删除的文件数量
        """
        if max_age_days is None:
            retention_config = self.data_logging_config.get('retention', {})
            # 支持 'days' 和 'max_days' 两种配置键名
            max_age_days = retention_config.get('days') or retention_config.get('max_days', 30)

        # 确保max_age_days不为None且为有效值
        if max_age_days is None or not isinstance(max_age_days, (int, float)) or max_age_days <= 0:
            max_age_days = 30  # 默认30天

        return self.cleanup_temp_files(int(max_age_days) * 24)  # 转换为小时
    
    def _prepare_log_data(self, log_entry: LLMLogEntry, include_response: bool = True) -> Dict[str, Any]:
        """
        准备日志数据用于保存
        
        Args:
            log_entry: LLM日志条目
            include_response: 是否包含响应内容
            
        Returns:
            Dict: 准备好的日志数据
        """
        save_data = {
            'request_id': log_entry.request_id,
            'timestamp': log_entry.timestamp.isoformat(),
            'source_module': log_entry.source_module,
            'request_type': log_entry.request_type,
            'model': log_entry.model,
            'prompt_length': log_entry.prompt_length,
            'response_length': log_entry.response_length,
            'response_time': log_entry.response_time,
            'token_usage': log_entry.token_usage,
            'success': log_entry.success,
            'error_message': log_entry.error_message,
            'context_info': log_entry.context_info
        }
        
        # 根据配置决定是否保存完整内容
        if self.data_logging_config.get('save_content', True):
            save_data['request_content'] = log_entry.request_content
            if include_response:
                save_data['response_content'] = log_entry.response_content
        
        return save_data
    
    def _matches_filters(self, log_data: Dict[str, Any], filters: dict = None) -> bool:
        """
        检查日志数据是否匹配过滤条件
        
        Args:
            log_data: 日志数据
            filters: 过滤条件
            
        Returns:
            bool: 是否匹配
        """
        if not filters:
            return True
        
        for key, value in filters.items():
            if key not in log_data:
                continue
            
            if isinstance(value, list):
                if log_data[key] not in value:
                    return False
            elif log_data[key] != value:
                return False
        
        return True