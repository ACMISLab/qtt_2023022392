"""
配置管理器模块

负责YAML配置文件的加载、解析、验证和缓存管理。
支持环境变量替换、配置验证和热刷新功能。
"""

import os
import re
import copy
from pathlib import Path
from typing import Dict, Any, Optional, Union, List, Match
import yaml


class ConfigManager:
    """
    配置管理器，单例模式
    
    功能：
    - YAML配置文件加载和解析
    - 环境变量替换支持
    - 配置数据验证
    - 配置缓存和热刷新
    - 分层配置访问接口
    """
    
    def __init__(self, config_path: str = "config/config.yaml") -> None:
        """
        初始化配置管理器
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config_data = {}
        self._load_config()
    
    def _load_config(self) -> None:
        """加载配置文件"""
        try:
            if not os.path.exists(self.config_path):
                raise FileNotFoundError(f"配置文件不存在: {self.config_path}")
                
            with open(self.config_path, 'r', encoding='utf-8') as f:
                raw_config = yaml.safe_load(f)
                
            if raw_config is None:
                raise ValueError(f"配置文件为空或格式错误: {self.config_path}")
                
            # 首先替换环境变量
            config_with_env = self._replace_env_vars(raw_config)
            
            # 然后解析配置内部的变量引用
            self.config_data = self._resolve_config_variables_iterative(config_with_env)
            
        except FileNotFoundError:
            print(f"配置文件不存在: {self.config_path}")
            print("请创建配置文件并填写必要的配置项")
            self.config_data = {}
        except yaml.YAMLError as e:
            print(f"配置文件格式错误: {e}")
            print("请检查YAML语法是否正确")
            self.config_data = {}
        except Exception as e:
            print(f"加载配置文件时出错: {e}")
            self.config_data = {}
    
    def _resolve_config_variables_iterative(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """迭代解析配置变量，直到没有更多变量需要解析"""
        from shared.config_utils import ConfigUtils
        
        max_iterations = 5  # 防止循环引用
        current_config = config
        
        for i in range(max_iterations):
            resolved_config = ConfigUtils.resolve_config_dict(current_config, current_config)
            
            # 检查是否还有未解析的变量
            if self._has_unresolved_variables(resolved_config):
                current_config = resolved_config
                continue
            else:
                return resolved_config
        
        # 如果达到最大迭代次数，返回当前结果
        return current_config
    
    def _has_unresolved_variables(self, config: Any) -> bool:
        """检查配置中是否还有未解析的变量"""
        if isinstance(config, dict):
            return any(self._has_unresolved_variables(v) for v in config.values())
        elif isinstance(config, list):
            return any(self._has_unresolved_variables(item) for item in config)
        elif isinstance(config, str):
            return '${' in config and '}' in config
        else:
            return False
    
    def _replace_env_vars(self, config: Any) -> Any:
        """递归替换配置中的环境变量
        
        支持格式：
        - ${VAR_NAME}: 直接替换
        - ${VAR_NAME:default}: 如果环境变量不存在，使用默认值
        """
        if isinstance(config, dict):
            return {k: self._replace_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [self._replace_env_vars(item) for item in config]
        elif isinstance(config, str):
            return self._replace_string_env_vars(config)
        else:
            return config
    
    def _replace_string_env_vars(self, text: str) -> str:
        """替换字符串中的环境变量（只处理不包含点号的变量名）"""
        def replace_match(match: Match[str]) -> str:
            var_expr = match.group(1)
            
            # 如果变量名包含点号，说明是配置内部变量引用，不在这里处理
            if '.' in var_expr:
                return match.group(0)  # 保持原样
            
            if ':' in var_expr:
                var_name, default = var_expr.split(':', 1)
                return os.getenv(var_name, default)
            else:
                env_value = os.getenv(var_expr)
                if env_value is None:
                    # 环境变量不存在，返回一个明显的错误标记
                    return f"__MISSING_ENV_VAR_{var_expr}__"
                return env_value
        
        return re.sub(r'\$\{([^}]+)\}', replace_match, text)
    
    def get_config(self, path: Optional[str] = None) -> Any:
        """获取配置项
        
        Args:
            path: 配置路径，如 'compiler.gcc_path' 或 'llm.model'，为None时返回全部配置
            
        Returns:
            配置值，如果不存在则提示用户配置
        """
        if path is None:
            return self.config_data
            
        keys = path.split('.')
        current = self.config_data
        
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                self._prompt_missing_config(path)
                return None
            current = current[key]
        
        # 检查是否包含未解析的环境变量
        if isinstance(current, str) and "__MISSING_ENV_VAR_" in current:
            # 提取环境变量名
            import re
            match = re.search(r'__MISSING_ENV_VAR_(.+)__', current)
            if match:
                env_var_name = match.group(1)
                self._prompt_missing_env_var(path, env_var_name)
                return None
        
        return current
    
    def _prompt_missing_config(self, path: str) -> None:
        """提示用户配置缺失项"""
        try:
            print(f"[WARNING] 配置项缺失: {path}")
            print(f"请在配置文件 {self.config_path} 中添加该配置项")
        except UnicodeEncodeError:
            # Windows GBK编码环境下可能出错，使用ASCII兼容的输出
            pass
        
        # 根据配置路径提供一些建议
        suggestions = {
            'compiler.gcc_path': '编译器路径，例如: /usr/bin/gcc',
            'compiler.flags': '编译选项，例如: ["-march=rv64gcv_zvfh", "-O2"]',
            'llm.api_key': 'LLM API密钥',
            'llm.model': 'LLM模型名称，例如: gpt-4',
            'llm.base_url': 'LLM API基础URL',
            'rag.vector_db_path': '向量数据库路径',
            'rag.embedding_model': '嵌入模型名称',
            'generator.max_iterations': '最大迭代次数，例如: 3',
            'tester.timeout': '测试超时时间（秒），例如: 30',
            'conditional_compilation.rvv_enabled_flags': 'RVV启用时的编译标志，例如: ["-D__riscv_vector=1", "-march=rv64gcv_zvfh"]',
            'conditional_compilation.rvv_disabled_flags': 'RVV禁用时的编译标志，例如: ["-D__riscv_vector=0", "-march=rv64gc"]',
            'conditional_compilation.optimization_levels': '优化级别配置，例如: {"semantic_test": "-O0", "performance_test": "-O3"}',
            'performance_validation.improvement_threshold.default': '默认性能提升率阈值（百分比），例如: 10.0',
            'performance_validation.perf_analysis.enabled': '是否启用perf分析，例如: true',
            'performance_validation.perf_analysis.record.events': 'perf记录事件类型，例如: "cpu-clock"',
            'performance_validation.perf_analysis.record.sample_frequency': 'perf采样频率，例如: 1000',
            'performance_validation.performance_test.repeat_count': '性能测试重复次数，例如: 10',
            'performance_validation.performance_test.timeout': '性能测试超时时间（秒），例如: 300'
        }
        
        if path in suggestions:
            print(f"建议配置: {suggestions[path]}")
    
    def _prompt_missing_env_var(self, config_path: str, env_var_name: str) -> None:
        """提示用户环境变量缺失"""
        print(f"[ERROR] 环境变量未设置: {env_var_name} (配置项: {config_path})")
        print(f"请设置环境变量或在配置文件中提供默认值")
        
        # 提供设置环境变量的建议
        env_suggestions = {
            'SILICONFLOW_API_KEY': {
                'description': 'SiliconFlow API密钥',
                'windows': f'$env:{env_var_name}="REDACTED_API_KEY"',
                'linux': f'export {env_var_name}="REDACTED_API_KEY"',
                'config_alternative': f'在配置文件中使用 "${{{env_var_name}}}" 并通过环境变量提供密钥'
            },
            'DEEPSEEK_API_KEY': {
                'description': 'DeepSeek API密钥',
                'windows': f'$env:{env_var_name}="REDACTED_API_KEY"',
                'linux': f'export {env_var_name}="REDACTED_API_KEY"',
                'config_alternative': f'将配置文件中的 "${{{env_var_name}}}" 直接替换为您的API密钥'
            },
            'GCC_PATH': {
                'description': 'GCC编译器路径',
                'windows': f'$env:{env_var_name}="C:\\msys64\\mingw64\\bin\\gcc.exe"',
                'linux': f'export {env_var_name}="/usr/bin/gcc"',
                'config_alternative': f'将配置文件中的 "${{{env_var_name}}}" 替换为编译器路径'
            }
        }
        
        if env_var_name in env_suggestions:
            suggestion = env_suggestions[env_var_name]
            print(f"说明: {suggestion['description']}")
            print("设置方法:")
            print(f"  Windows PowerShell: {suggestion['windows']}")
            print(f"  Linux/Mac: {suggestion['linux']}")
            print(f"  或者: {suggestion['config_alternative']}")
        else:
            print(f"设置方法:")
            print(f"  Windows PowerShell: $env:{env_var_name}=\"your-value-here\"")
            print(f"  Linux/Mac: export {env_var_name}=\"your-value-here\"")
            print(f"  或者: 在配置文件中直接提供值而不使用环境变量")
    
    def get_compiler_config(self) -> Dict[str, Any]:
        """获取编译器配置"""
        config = self.get_config('compiler')
        return config if config else {}
    
    def get_llm_config(self) -> Dict[str, Any]:
        """获取LLM配置"""
        config = self.get_config('llm') or {}

        # Ensure missing env vars for llm.api_key are surfaced with a clear prompt.
        api_key = self.get_config('llm.api_key')
        if api_key is None:
            config.pop('api_key', None)
        else:
            config['api_key'] = api_key

        return config
    
    def get_rag_config(self) -> Dict[str, Any]:
        """获取RAG配置"""
        config = self.get_config('rag')
        return config if config else {}
    
    def get_generator_config(self) -> Dict[str, Any]:
        """获取代码生成器配置"""
        config = self.get_config('generator')
        return config if config else {}
    
    def get_tester_config(self) -> Dict[str, Any]:
        """获取测试器配置"""
        config = self.get_config('tester')
        return config if config else {}
    
    def get_prompt_config(self) -> Dict[str, Any]:
        """获取Prompt模块配置"""
        config = self.get_config('prompts')
        return config if config else {}
    
    def get_conditional_compilation_config(self) -> Dict[str, Any]:
        """获取条件编译配置"""
        config = self.get_config('conditional_compilation')
        return config if config else {}
    
    def get_validation_config(self) -> Dict[str, Any]:
        """获取验证模块配置"""
        config = self.get_config('validation')
        return config if config else {}
    
    def get_performance_validation_config(self) -> Dict[str, Any]:
        """获取性能验证配置"""
        config = self.get_config('performance_validation')
        return config if config else {}
    
    def get_info_config(self) -> Dict[str, Any]:
        """获取info模块配置"""
        config = self.get_config('info')
        return config if config else {}
    
    def get_vectorization_analyzer_config(self) -> Dict[str, Any]:
        """获取向量化分析器配置"""
        config = self.get_config('info.vectorization_analyzer')
        return config if config else {}
    
    def has_config(self, path: str) -> bool:
        """检查配置项是否存在"""
        keys = path.split('.')
        current = self.config_data
        
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                return False
            current = current[key]
        
        return True
    
    def validate_config(self) -> bool:
        """验证配置完整性"""
        required_configs = [
            'compiler.gcc_path',
            'compiler.flags',
            'llm.api_key',
            'llm.model'
        ]
        
        # 条件编译相关的必要配置
        conditional_compilation_configs = [
            'conditional_compilation.rvv_enabled_flags',
            'conditional_compilation.rvv_disabled_flags',
            'conditional_compilation.optimization_levels'
        ]
        
        # 向量化分析器相关的可选配置（用于验证格式）
        vectorization_analyzer_configs = [
            'info.vectorization_analyzer.compiler.default_type',
            'info.vectorization_analyzer.compiler.default_flags',
            'info.vectorization_analyzer.analysis.min_vector_instructions'
        ]
        
        # 验证基础配置
        missing_configs = []
        for config_path in required_configs:
            if not self.has_config(config_path):
                missing_configs.append(config_path)
        
        # 验证条件编译配置
        missing_conditional_configs = []
        for config_path in conditional_compilation_configs:
            if not self.has_config(config_path):
                missing_conditional_configs.append(config_path)
        
        # 报告缺失的配置
        if missing_configs or missing_conditional_configs:
            print("[ERROR] 配置验证失败，以下配置项缺失：")
            
            if missing_configs:
                print("  基础配置：")
                for config in missing_configs:
                    print(f"   - {config}")
            
            if missing_conditional_configs:
                print("  条件编译配置：")
                for config in missing_conditional_configs:
                    print(f"   - {config}")
            
            print(f"\n请在配置文件 {self.config_path} 中添加这些配置项")
            return False
        
        # 验证条件编译配置的有效性
        if not self._validate_conditional_compilation_config():
            return False
        
        # 验证向量化分析器配置的有效性（如果存在）
        if not self._validate_vectorization_analyzer_config():
            return False
        
        print("[OK] 配置验证通过")
        return True
    
    def _validate_conditional_compilation_config(self) -> bool:
        """验证条件编译配置的有效性"""
        cc_config = self.get_conditional_compilation_config()
        if not cc_config:
            return True  # 如果没有条件编译配置，跳过验证
        
        # 验证编译标志
        rvv_enabled = cc_config.get('rvv_enabled_flags', [])
        rvv_disabled = cc_config.get('rvv_disabled_flags', [])
        
        if not isinstance(rvv_enabled, list) or not isinstance(rvv_disabled, list):
            print("[ERROR] 条件编译配置错误：rvv_enabled_flags 和 rvv_disabled_flags 必须是列表")
            return False
        
        if not rvv_enabled or not rvv_disabled:
            print("[ERROR] 条件编译配置错误：rvv_enabled_flags 和 rvv_disabled_flags 不能为空")
            return False
        
        # 验证优化级别配置
        opt_levels = cc_config.get('optimization_levels', {})
        if not isinstance(opt_levels, dict):
            print("[ERROR] 条件编译配置错误：optimization_levels 必须是字典")
            return False
        
        required_opt_levels = ['semantic_test', 'performance_test']
        for level in required_opt_levels:
            if level not in opt_levels:
                print(f"[ERROR] 条件编译配置错误：缺少优化级别配置 '{level}'")
                return False
        
        return True
    
    def _validate_vectorization_analyzer_config(self) -> bool:
        """验证向量化分析器配置的有效性"""
        va_config = self.get_vectorization_analyzer_config()
        if not va_config:
            # 如果没有向量化分析器配置，跳过验证（这是可选的）
            return True
        
        # 验证编译器配置
        compiler_config = va_config.get('compiler', {})
        if compiler_config:
            # 验证编译器类型
            default_type = compiler_config.get('default_type', 'gcc')
            fallback_type = compiler_config.get('fallback_type', 'clang')
            valid_compilers = ['gcc', 'clang']
            
            if default_type not in valid_compilers:
                print(f"[ERROR] 向量化分析器配置错误：default_type '{default_type}' 必须是 {valid_compilers} 之一")
                return False
            
            if fallback_type not in valid_compilers:
                print(f"[ERROR] 向量化分析器配置错误：fallback_type '{fallback_type}' 必须是 {valid_compilers} 之一")
                return False
            
            # 验证编译标志
            default_flags = compiler_config.get('default_flags', [])
            if not isinstance(default_flags, list):
                print("[ERROR] 向量化分析器配置错误：default_flags 必须是列表")
                return False
            
            if not default_flags:
                print("[ERROR] 向量化分析器配置错误：default_flags 不能为空")
                return False
            
            # 验证超时时间
            timeout = compiler_config.get('timeout', 300)
            if not isinstance(timeout, (int, float)) or timeout <= 0:
                print("[ERROR] 向量化分析器配置错误：timeout 必须是正数")
                return False
        
        # 验证分析配置
        analysis_config = va_config.get('analysis', {})
        if analysis_config:
            # 验证最小向量指令数量
            min_instructions = analysis_config.get('min_vector_instructions', 3)
            if not isinstance(min_instructions, int) or min_instructions < 0:
                print("[ERROR] 向量化分析器配置错误：min_vector_instructions 必须是非负整数")
                return False
            
            # 验证向量指令模式
            pattern = analysis_config.get('vector_instruction_pattern', '')
            if pattern and not isinstance(pattern, str):
                print("[ERROR] 向量化分析器配置错误：vector_instruction_pattern 必须是字符串")
                return False
        
        # 验证错误处理配置
        error_config = va_config.get('error_handling', {})
        if error_config:
            # 验证编译器不可用时的行为
            action = error_config.get('compiler_unavailable_action', 'try_fallback')
            valid_actions = ['try_fallback', 'error', 'skip']
            if action not in valid_actions:
                print(f"[ERROR] 向量化分析器配置错误：compiler_unavailable_action '{action}' 必须是 {valid_actions} 之一")
                return False
            
            # 验证重试次数
            max_retries = error_config.get('max_retries', 2)
            if not isinstance(max_retries, int) or max_retries < 0:
                print("[ERROR] 向量化分析器配置错误：max_retries 必须是非负整数")
                return False
        
        return True
    
    def refresh_config(self) -> None:
        """重新加载配置文件"""
        self._load_config()
    
    def get_config_path(self) -> str:
        """获取配置文件路径"""
        return self.config_path
    
    def is_config_loaded(self) -> bool:
        """检查配置是否已加载"""
        return bool(self.config_data)
