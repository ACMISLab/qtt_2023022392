# 模块设计文档 - utils（工具模块）

## 1. 模块概述

### 1.1 职责
- 提供统一的日志配置与 logger 获取能力
- 提供文件/目录常用操作与临时文件管理能力
- 提供时间测量与格式化工具

### 1.2 依赖
- 标准库：`logging`, `sys`, `datetime`, `pathlib`, `os`, `tempfile`, `time`, `fnmatch`, `shutil`

### 1.3 设计原则
- **小而确定**：仅保留通用能力，不引入业务状态
- **可复用**：作为多个模块共享的工具
- **简洁优先**：避免过度抽象

## 2. 接口设计

### 2.1 日志工具（logging_utils.py）

```python
import logging
from pathlib import Path
from typing import Optional


def setup_logging(
    log_dir: Path,
    log_level: str = "INFO",
    log_to_console: bool = True,
    log_to_file: bool = True,
    log_format: Optional[str] = None,
) -> logging.Logger:
    """
    初始化日志系统。

    Args:
        log_dir: 日志文件目录
        log_level: 日志级别（DEBUG/INFO/WARNING/ERROR/CRITICAL）
        log_to_console: 是否输出到控制台
        log_to_file: 是否输出到文件
        log_format: 日志格式（默认含时间戳、模块名、级别）

    Returns:
        根 logger 实例

    Raises:
        ValueError: log_level 非法时
    """
    ...


def get_logger(name: str) -> logging.Logger:
    """获取指定名称的 logger。"""
    ...


def get_log_dir() -> Optional[Path]:
    """返回当前日志目录（未配置时返回 None）。"""
    ...
```

### 2.2 文件工具（file_utils.py）

```python
from pathlib import Path
from typing import List, Optional


def ensure_dir(path: Path) -> Path:
    """确保目录存在（递归创建），返回目录路径。"""
    ...


def write_temp_file(
    content: str,
    suffix: str = ".c",
    prefix: str = "rvv_",
    dir: Optional[Path] = None,
) -> Path:
    """写入临时文件，返回文件路径。失败时抛出 IOError。"""
    ...


def read_file_safe(path: Path, encoding: str = "utf-8") -> Optional[str]:
    """安全读取文件，失败时返回 None。"""
    ...


def write_file_safe(
    path: Path,
    content: str,
    encoding: str = "utf-8",
    create_dirs: bool = True,
) -> bool:
    """安全写入文件，成功返回 True，失败返回 False。"""
    ...


def cleanup_temp_files(
    pattern: str = "rvv_*",
    dir: Optional[Path] = None,
    older_than_hours: float = 24,
) -> int:
    """清理临时文件，返回删除数量。"""
    ...


def list_files(
    directory: Path,
    pattern: str = "*",
    recursive: bool = False,
) -> List[Path]:
    """列出目录中的文件。"""
    ...
```

### 2.3 时间工具（time_utils.py）

```python
import time
from typing import Optional


class Timer:
    """简单计时器，用于性能测量。"""

    def __init__(self) -> None:
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None

    def start(self) -> None:
        """开始计时。"""
        self._start_time = time.perf_counter_ns()
        self._end_time = None

    def stop(self) -> int:
        """停止计时，返回纳秒数。"""
        self._end_time = time.perf_counter_ns()
        return self.elapsed_ns()

    def elapsed_ns(self) -> int:
        """获取已用时间（纳秒）。"""
        if self._start_time is None:
            return 0
        end = self._end_time or time.perf_counter_ns()
        return int(end - self._start_time)

    def elapsed_ms(self) -> float:
        """获取已用时间（毫秒）。"""
        return self.elapsed_ns() / 1_000_000

    def elapsed_s(self) -> float:
        """获取已用时间（秒）。"""
        return self.elapsed_ns() / 1_000_000_000


def format_duration(ns: int) -> str:
    """
    格式化时间间隔。

    Args:
        ns: 纳秒数

    Returns:
        人类可读的时间字符串（如 "1.23s"、"456ms"、"789us"）
    """
    if ns >= 1_000_000_000:
        return f"{ns / 1_000_000_000:.2f}s"
    elif ns >= 1_000_000:
        return f"{ns / 1_000_000:.2f}ms"
    elif ns >= 1_000:
        return f"{ns / 1_000:.2f}us"
    else:
        return f"{ns}ns"


def format_timestamp(timestamp: Optional[float] = None) -> str:
    """
    格式化时间戳为 ISO 格式字符串。

    Args:
        timestamp: Unix 时间戳（默认当前时间）

    Returns:
        ISO 格式时间字符串
    """
    ...
```

## 3. 使用示例

### 3.1 日志配置

```python
from pathlib import Path
from utils.logging_utils import setup_logging, get_logger

# 初始化日志
setup_logging(Path("logs"), log_level="INFO")
logger = get_logger(__name__)

logger.info("应用启动")
logger.debug("调试信息")  # 不会输出（级别低于 INFO）
```

### 3.2 文件操作

```python
from pathlib import Path
from utils.file_utils import write_temp_file, read_file_safe, cleanup_temp_files

# 写入临时文件
temp_path = write_temp_file("int main() { return 0; }", suffix=".c")
print(f"临时文件: {temp_path}")

# 读取文件
content = read_file_safe(temp_path)

# 清理 24 小时前的临时文件
deleted = cleanup_temp_files(older_than_hours=24)
print(f"清理了 {deleted} 个临时文件")
```

### 3.3 性能计时

```python
from utils.time_utils import Timer, format_duration

timer = Timer()
timer.start()

# ... 执行操作 ...

elapsed = timer.stop()
print(f"执行时间: {format_duration(elapsed)}")  # 输出如 "1.23ms"
```

## 4. 文件结构

```
utils/
├── __init__.py          # 导出主要工具
├── logging_utils.py     # 日志配置与获取
├── file_utils.py        # 文件操作工具
└── time_utils.py        # 时间测量工具
```

---

文档版本: 3.0
创建日期: 2026-02-06
更新日期: 2026-02-08
更新内容:
- 与 requirements.md 对齐
- 添加时间工具（Timer 类、format_duration 等）
- 简化接口设计，使用代码形式展示
- 添加完整使用示例
