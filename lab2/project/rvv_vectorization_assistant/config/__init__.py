"""
RVV内置函数优化器 - 配置模块

提供统一的配置管理和提示词模板接口，是整个项目的基础设施模块。
所有其他模块都通过此模块获取配置信息和提示词模板。

主要功能：
- 统一配置管理（YAML格式）
- 提示词模板管理
- 环境变量支持
- 配置验证和缓存
- 热刷新支持

使用示例：
    from config import get_config, get_compiler_config, get_prompt
    
    # 获取编译器配置
    compiler_config = get_compiler_config()
    
    # 获取LLM配置
    llm_config = get_llm_config("generator")
    
    # 获取提示词
    prompt = get_prompt("initial_generation", func_info=data, knowledge=rag_result)
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional, TYPE_CHECKING

# 确保模块路径正确
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from .settings import ConfigManager

# 导入prompts模块（从独立的prompts包）
try:
    # 添加父目录到路径以便导入prompts包
    parent_dir = current_dir.parent
    if str(parent_dir) not in sys.path:
        sys.path.insert(0, str(parent_dir))
    
    from prompts import PromptManager
    PROMPTS_AVAILABLE = True
except ImportError as e:
    print(f"[WARN] Prompts模块不可用: {e}")
    PromptManager = None
    PROMPTS_AVAILABLE = False

if TYPE_CHECKING:
    from prompts import PromptManager

# 全局单例实例
_config_manager: Optional[ConfigManager] = None
_prompt_manager: Optional["PromptManager"] = None

def _get_config_manager() -> ConfigManager:
    """获取配置管理器单例"""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager

def _get_prompt_manager() -> "PromptManager":
    """获取提示词管理器单例"""
    global _prompt_manager
    if _prompt_manager is None:
        if not PROMPTS_AVAILABLE:
            raise ImportError("Prompts模块不可用，请检查安装")
        # 传递配置管理器实例和目录管理器
        config_manager = _get_config_manager()
        from prompts.directory_manager import PromptsDirectoryManager
        prompts_directory_manager = PromptsDirectoryManager(config_manager)
        _prompt_manager = PromptManager(config_manager, prompts_directory_manager)
    return _prompt_manager

# =============================================================================
# 管理API
# =============================================================================

def refresh_config(config_path: Optional[str] = None) -> None:
    """
    刷新配置
    
    Args:
        config_path: 配置文件路径，默认使用 config/config.yaml
    """
    global _config_manager, _prompt_manager
    
    # 重新初始化配置管理器
    _config_manager = ConfigManager(config_path)
    
    # 重新初始化提示词管理器（仅在可用时）
    if PROMPTS_AVAILABLE and PromptManager is not None:
        from prompts.directory_manager import PromptsDirectoryManager
        prompts_directory_manager = PromptsDirectoryManager(_config_manager)
        _prompt_manager = PromptManager(_config_manager, prompts_directory_manager)
    else:
        print("[WARN] Prompts模块不可用: 跳过提示词管理器初始化")
        _prompt_manager = None

def validate_config() -> bool:
    """
    验证当前配置的有效性
    
    Returns:
        配置是否有效
    """
    try:
        manager = _get_config_manager()
        return manager.validate_config()
    except Exception as e:
        print(f"配置验证失败: {e}")
        return False

def get_config_manager(config_path: Optional[str] = None) -> ConfigManager:
    """
    对外统一获取配置管理器实例
    Args:
        config_path: 可选，指定配置文件路径
    Returns:
        ConfigManager单例
    """
    global _config_manager
    if _config_manager is None or config_path is not None:
        _config_manager = ConfigManager(config_path)
    return _config_manager

# =============================================================================
# 模块初始化
# =============================================================================

def initialize(config_path: Optional[str] = None) -> bool:
    """
    初始化配置模块
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        初始化是否成功
    """
    try:
        refresh_config(config_path)
        if not validate_config():
            print("警告: 配置验证失败，使用默认配置")
            return False
        return True
    except Exception as e:
        print(f"配置模块初始化失败: {e}")
        return False

# 自动初始化（使用默认配置）
try:
    # 尝试使用默认配置文件路径
    default_config_path = Path(__file__).parent / "config.yaml"
    if default_config_path.exists():
        initialize(str(default_config_path))
    else:
        # 如果默认配置文件不存在，创建空配置管理器（使用内置默认配置）
        _config_manager = ConfigManager()
        if PROMPTS_AVAILABLE and PromptManager is not None:
            from prompts.directory_manager import PromptsDirectoryManager
            prompts_directory_manager = PromptsDirectoryManager(_config_manager)
            _prompt_manager = PromptManager(_config_manager, prompts_directory_manager)
        else:
            print("[WARN] Prompts模块不可用: 跳过提示词管理器初始化")
            _prompt_manager = None
except Exception as e:
    print(f"配置模块自动初始化失败: {e}")
    # 创建空实例，避免导入错误
    _config_manager = ConfigManager()
    if PROMPTS_AVAILABLE and PromptManager is not None:
        from prompts.directory_manager import PromptsDirectoryManager
        prompts_directory_manager = PromptsDirectoryManager(_config_manager)
        _prompt_manager = PromptManager(_config_manager, prompts_directory_manager)
    else:
        print("[WARN] Prompts模块不可用: 跳过提示词管理器初始化")
        _prompt_manager = None

# 导出公共API
__all__ = [
    # 管理功能
    "refresh_config",
    "validate_config",
    "initialize",
    "get_config_manager"
]
