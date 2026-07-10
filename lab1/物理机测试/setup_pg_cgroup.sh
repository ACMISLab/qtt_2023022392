#!/bin/bash

# ===========================================
# 增强的 cgroup 管理脚本
# 功能:
# - 完整的日志记录
# - 错误处理和回滚机制
# - 信号捕获和清理
# ===========================================

# sg2044 的cgroup2 挂载命令：mount -t cgroup2 none /sys/fs/cgroup

# 配置变量
CURRENT_DIR=$(dirname "$(realpath "$0")")
LOG_FILE="$CURRENT_DIR/cgroup_manager.log"
CGROUP_OPERATIONS=()
CGROUP_ROOT="/sys/fs/cgroup"
VERBOSE=false
PG_USER="qtt"
CGROUP_NAME="pg_limits"

# ===========================================
# 日志函数
# ===========================================

# 记录信息日志
log_info() {
    local timestamp=$(date "+%Y-%m-%d %H:%M:%S")
    echo -e "[$timestamp] [INFO] $1" | tee -a "$LOG_FILE"
}

# 记录警告日志
log_warn() {
    local timestamp=$(date "+%Y-%m-%d %H:%M:%S")
    echo -e "[$timestamp] [WARN] $1" | tee -a "$LOG_FILE"
}

# 记录错误日志
log_error() {
    local timestamp=$(date "+%Y-%m-%d %H:%M:%S")
    echo -e "[$timestamp] [ERROR] $1" | tee -a "$LOG_FILE"
}

# 记录调试日志
log_debug() {
    if [ "$VERBOSE" = true ]; then
        local timestamp=$(date "+%Y-%m-%d %H:%M:%S")
        echo -e "[$timestamp] [DEBUG] $1" | tee -a "$LOG_FILE"
    fi
}

# ===========================================
# 清理与回滚函数
# ===========================================

# 初始化日志文件
init_log() {
    if [ ! -f "$LOG_FILE" ]; then
        touch "$LOG_FILE"
        log_info "创建日志文件 $LOG_FILE"
    fi
    log_info "========== 脚本开始执行 =========="
    log_info "当前用户: $(whoami)"
    log_info "cgroup 根目录: $CGROUP_ROOT"
}

# 清理函数 - 中断时调用
cleanup() {
    log_warn "接收到中断信号，开始清理..."
    rollback
    log_info "========== 脚本被中断，清理完成 =========="
    exit 1
}

# 回滚函数 - 失败时回滚所有操作
rollback() {
    log_info "开始回滚操作..."
    
    # 按照相反的顺序执行回滚操作
    for ((i=${#CGROUP_OPERATIONS[@]}-1; i>=0; i--)); do
        local operation="${CGROUP_OPERATIONS[$i]}"
        log_info "回滚操作: $operation"
        
        # 解析操作字符串并执行相应的回滚
        IFS='|' read -r op_type op_target op_data <<< "$operation"
        
        case "$op_type" in
            "CREATE_DIR")
                if [ -d "$op_target" ]; then
                    log_debug "删除目录: $op_target"
                    rmdir "$op_target" 2>/dev/null || log_warn "无法删除目录: $op_target"
                fi
                ;;
            "WRITE_FILE")
                if [ -f "$op_target" ]; then
                    log_debug "恢复文件内容: $op_target 到原始值: $op_data"
                    if [ -z "$op_data" ]; then
                        # 如果原始值为空，则清空文件
                        : > "$op_target" 2>/dev/null || log_warn "无法清空文件: $op_target"
                    else
                        # 恢复原始值
                        echo "$op_data" > "$op_target" 2>/dev/null || log_warn "无法恢复文件: $op_target"
                    fi
                fi
                ;;
        esac
    done
    
    # 清空操作记录
    CGROUP_OPERATIONS=()
    log_info "回滚完成"
}

# ===========================================
# 核心功能函数
# ===========================================

# 安全创建目录 - 记录操作以便回滚
safe_mkdir() {
    local dir_path="$1"
    
    if [ ! -d "$dir_path" ]; then
        log_debug "创建目录: $dir_path"
        mkdir -p "$dir_path"
        if [ $? -eq 0 ]; then
            # 记录此操作以便回滚
            CGROUP_OPERATIONS+=("CREATE_DIR|$dir_path|")
            log_info "成功创建目录: $dir_path"
            return 0
        else
            log_error "创建目录失败: $dir_path"
            return 1
        fi
    else
        log_debug "目录已存在: $dir_path"
        return 0
    fi
}

# 安全写入文件 - 记录操作以便回滚
safe_write_file() {
    local file_path="$1"
    local new_content="$2"
    local old_content=""
    
    # 如果文件存在，保存其原始内容
    if [ -f "$file_path" ]; then
        old_content=$(cat "$file_path" 2>/dev/null)
    fi
    
    log_debug "写入文件: $file_path, 内容: $new_content"
    echo "$new_content" > "$file_path"
    
    if [ $? -eq 0 ]; then
        # 记录此操作以便回滚
        CGROUP_OPERATIONS+=("WRITE_FILE|$file_path|$old_content")
        log_info "成功写入文件: $file_path"
        return 0
    else
        log_error "写入文件失败: $file_path"
        return 1
    fi
}

# 创建 cgroup
create_cgroup() {
    local cgroup_name="$1"
    local cgroup_path="$CGROUP_ROOT/$cgroup_name"
    
    log_info "创建 cgroup: $cgroup_name"
    
    # 检查 cgroup 是否已存在
    if [ -d "$cgroup_path" ]; then
        log_info "cgroup 已存在: $cgroup_name"
    else
        # 创建 cgroup 目录
        log_info "创建cgroup目录: $cgroup_path"
        sudo mkdir -p "$cgroup_path" || {
            log_error "创建 cgroup 目录失败: $cgroup_path"
            return 1
        }
    fi
    
    # 检查 cgroup 是否成功创建
    if [ ! -d "$cgroup_path" ]; then
        log_error "cgroup 目录创建失败: $cgroup_path"
        return 1
    fi
    
    # 检查是否有必要的控制器文件
    if [ ! -f "$cgroup_path/cgroup.procs" ]; then
        log_error "cgroup.procs 文件不存在: $cgroup_path/cgroup.procs"
        return 1
    fi
    
    # 检查控制器状态
    local available_controllers=$(cat "$CGROUP_ROOT/cgroup.controllers" 2>/dev/null)
    log_debug "可用控制器: $available_controllers"
    
    # 检查根cgroup的子树控制
    local subtree_control=$(cat "$CGROUP_ROOT/cgroup.subtree_control" 2>/dev/null)
    log_debug "当前根cgroup子树控制: $subtree_control"
    
    # 确保内存控制器在根cgroup上启用
    if [[ "$available_controllers" == *"memory"* ]]; then
        if [[ "$subtree_control" != *"+memory"* ]]; then
            log_info "在根cgroup上启用内存控制器"
            echo "+memory" | sudo tee "$CGROUP_ROOT/cgroup.subtree_control" >/dev/null || {
                log_warn "在根cgroup上启用内存控制器失败，但将继续执行"
            }
        else
            log_info "内存控制器已在根cgroup上启用"
        fi
    else
        log_warn "内存控制器不可用"
    fi
    
    # 如果是cgroup v2，需要设置cpuset.mems
    if [ -f "$cgroup_path/cpuset.mems" ]; then
        log_info "设置cpuset.mems"
        local parent_mems=$(cat "$CGROUP_ROOT/cpuset.mems" 2>/dev/null || echo "0")
        echo "$parent_mems" | sudo tee "$cgroup_path/cpuset.mems" >/dev/null || {
            log_warn "设置cpuset.mems失败，但将继续执行"
        }
    fi
    
    log_info "cgroup 创建成功: $cgroup_name"
    return 0
}

# 设置 cgroup 参数
set_cgroup_param() {
    local cgroup_name="$1"
    local param_name="$2"
    local param_value="$3"
    local param_file="$CGROUP_ROOT/$cgroup_name/$param_name"
    
    log_info "设置 cgroup 参数: $cgroup_name/$param_name = $param_value"
    
    # 检查参数文件是否存在
    if [ ! -f "$param_file" ]; then
        log_error "参数文件不存在: $param_file"
        return 1
    fi
    
    # 使用与test.sh相同的方法设置参数
    echo "$param_value" | sudo tee "$param_file" >/dev/null
    local result=$?
    
    if [ $result -eq 0 ]; then
        log_info "成功设置 cgroup 参数: $cgroup_name/$param_name = $param_value"
        return 0
    else
        log_error "设置 cgroup 参数失败: $cgroup_name/$param_name = $param_value"
        return 1
    fi
}

# 添加进程到 cgroup
add_process_to_cgroup() {
    local cgroup_name="$1"
    local pid="$2"
    local procs_file="$CGROUP_ROOT/$cgroup_name/cgroup.procs"
    
    log_info "添加进程 $pid 到 cgroup: $cgroup_name"
    
    # 检查进程是否存在
    if ! ps -p "$pid" > /dev/null; then
        log_error "进程 $pid 不存在"
        return 1
    fi
    
    # 检查进程当前所在的cgroup
    local current_cgroup=$(cat /proc/$pid/cgroup 2>/dev/null | grep "::" | cut -d: -f3)
    if [ -n "$current_cgroup" ]; then
        log_info "进程 $pid 当前在 cgroup: $current_cgroup"
        
        # 检查是否在systemd管理的cgroup中
        if [[ "$current_cgroup" == */user.slice/* || "$current_cgroup" == */system.slice/* ]]; then
            log_warn "进程 $pid 在systemd管理的cgroup中，无法直接移动"
            return 2  # 特殊返回码，表示systemd管理的进程
        fi
    fi
    
    # 检查进程是否已经在目标cgroup中
    if grep -q "^$pid$" "$procs_file" 2>/dev/null; then
        log_info "进程 $pid 已经在 cgroup: $cgroup_name 中"
        return 0
    fi
    
    # 使用与test.sh相同的方法添加进程
    log_debug "使用tee添加进程 $pid 到 $procs_file"
    echo "$pid" | sudo tee "$procs_file" >/dev/null 2>&1
    local result=$?
    
    # 验证进程是否真的被添加了
    if [ $result -eq 0 ] && grep -q "^$pid$" "$procs_file" 2>/dev/null; then
        log_info "成功添加进程 $pid 到 cgroup: $cgroup_name"
        return 0
    else
        log_error "添加进程 $pid 到 cgroup 失败，错误代码: $result"
        return 1
    fi
}

# 使用systemd-run创建一个新的scope并将其放入我们的cgroup
setup_systemd_scope() {
    local cgroup_name="$1"
    local cpu_list="$2"
    local scope_name="pg_monitor"
    
    # 检查systemd-run命令是否可用
    if ! command -v systemd-run &> /dev/null; then
        log_error "systemd-run命令不可用，无法创建systemd scope"
        return 1
    fi
    
    log_info "创建systemd scope: $scope_name 并将其放入cgroup: $cgroup_name"
    
    # 使用更简单的systemd-run命令
    sudo systemd-run --unit="$scope_name" --scope --property="Delegate=yes" --property="CPUAccounting=yes" --property="MemoryAccounting=yes" sleep infinity &
    
    # 获取新创建的scope的PID
    local scope_pid=$!
    
    # 等待scope创建完成
    sleep 2
    
    # 检查scope是否创建成功
    if ! systemctl is-active "$scope_name" &> /dev/null; then
        log_error "创建systemd scope失败"
        return 1
    fi
    
    log_info "成功创建systemd scope: $scope_name"
    
    # 获取scope的cgroup路径
    local scope_cgroup=$(systemctl show -p ControlGroup "$scope_name" | cut -d= -f2)
    
    if [ -z "$scope_cgroup" ]; then
        log_error "无法获取scope的cgroup路径"
        return 1
    fi
    
    log_info "scope的cgroup路径: $scope_cgroup"
    log_info "将PostgreSQL进程移动到scope: $scope_name"
    
    # 将PostgreSQL进程移动到新的scope
    local postgres_pids=$(pgrep -u "$PG_USER" postgres 2>/dev/null)
    local moved_count=0
    
    for pid in $postgres_pids; do
        log_debug "尝试将进程 $pid 移动到scope cgroup: $CGROUP_ROOT$scope_cgroup/cgroup.procs"
        sudo sh -c "echo $pid > $CGROUP_ROOT$scope_cgroup/cgroup.procs" 2>/dev/null
        
        # 检查是否成功
        if grep -q "^$pid$" "$CGROUP_ROOT$scope_cgroup/cgroup.procs" 2>/dev/null; then
            log_info "成功将进程 $pid 移动到scope: $scope_name"
            moved_count=$((moved_count + 1))
        else
            log_warn "无法将进程 $pid 移动到scope: $scope_name"
        fi
    done
    
    log_info "已将 $moved_count 个PostgreSQL进程移动到systemd scope"
    
    # 将scope的内存限制设置为我们想要的值
    local scope_memory_file="$CGROUP_ROOT$scope_cgroup/memory.max"
    if [ -f "$scope_memory_file" ]; then
        log_info "设置scope的内存限制为 ${MEMORY_LIMIT_GB}GB"
        sudo sh -c "echo $MEMORY_LIMIT_BYTES > $scope_memory_file" 2>/dev/null
        if [ $? -eq 0 ]; then
            log_info "成功设置scope的内存限制"
        else
            log_warn "无法设置scope的内存限制"
        fi
    else
        log_warn "找不到scope的内存限制文件: $scope_memory_file"
    fi
    
    # 设置scope的CPU限制
    local scope_cpuset_file="$CGROUP_ROOT$scope_cgroup/cpuset.cpus"
    if [ -f "$scope_cpuset_file" ]; then
        log_info "设置scope的CPU核心限制为: $cpu_list"
        sudo sh -c "echo $cpu_list > $scope_cpuset_file" 2>/dev/null
        if [ $? -eq 0 ]; then
            log_info "成功设置scope的CPU核心限制"
        else
            log_warn "无法设置scope的CPU核心限制"
        fi
    elif [ -f "$CGROUP_ROOT$scope_cgroup/cpu.max" ]; then
        log_info "设置scope的CPU使用限制"
        # 设置CPU配额，例如使用80%的CPU时间
        sudo sh -c "echo 'max 100000' > $CGROUP_ROOT$scope_cgroup/cpu.max" 2>/dev/null
        if [ $? -eq 0 ]; then
            log_info "成功设置scope的CPU使用限制"
        else
            log_warn "无法设置scope的CPU使用限制"
        fi
    else
        log_warn "找不到scope的CPU限制相关文件: $scope_cpuset_file 或 $CGROUP_ROOT$scope_cgroup/cpu.max"
    fi
    
    return 0
}

# ===========================================
# 主函数
# ===========================================

main() {
    # 初始化
    init_log
    
    # 检查 cgroup v2 是否挂载
    if [ ! -d "$CGROUP_ROOT" ]; then
        log_error "找不到 cgroup 文件系统: $CGROUP_ROOT"
        return 1
    fi
    
    # 检查是否为 cgroup v2
    if [ ! -f "$CGROUP_ROOT/cgroup.controllers" ]; then
        log_error "不是 cgroup v2 文件系统"
        return 1
    else
        log_info "检测到 cgroup v2 文件系统"
    fi
    
    # 获取CPU核心数
    local total_cores=$(nproc)
    log_info "检测到总CPU核心数: $total_cores"
    
    # 设置CPU列表
    local cpu_list=""
    
    # 如果提供了CPU_CORES参数，则使用它
    if [ -n "$CPU_CORES" ]; then
        cpu_list="$CPU_CORES"
        log_info "使用用户指定的CPU核心: $cpu_list"
    else
        # 计算最后AUTO_CPU_COUNT个核心的范围
        local start_core=$((total_cores - AUTO_CPU_COUNT))
        local end_core=$((total_cores - 1))
        
        # 确保start_core不小于0
        if [ $start_core -lt 0 ]; then
            start_core=0
        fi
        
        # 构建CPU列表
        for ((i=start_core; i<=end_core; i++)); do
            if [ -z "$cpu_list" ]; then
                cpu_list="$i"
            else
                cpu_list="$cpu_list,$i"
            fi
        done
        
        log_info "自动选择最后 $AUTO_CPU_COUNT 个CPU核心: $cpu_list"
    fi
    
    # 检查可用控制器
    local available_controllers=$(cat "$CGROUP_ROOT/cgroup.controllers" 2>/dev/null)
    log_info "可用控制器: $available_controllers"
    
    # 检查内存控制器是否可用
    if [[ "$available_controllers" != *"memory"* ]]; then
        log_error "内存控制器不可用，无法继续"
        return 1
    fi
    
    # 检查根cgroup的子树控制
    local root_subtree_control=$(cat "$CGROUP_ROOT/cgroup.subtree_control" 2>/dev/null)
    log_info "当前根cgroup子树控制: $root_subtree_control"
    
    # 在根cgroup上启用必要的控制器
    log_info "在根cgroup上启用必要的控制器"
    
    # 启用内存控制器
    if [[ "$available_controllers" == *"memory"* ]]; then
        if [[ "$root_subtree_control" != *"+memory"* ]]; then
            log_info "启用内存控制器"
            sudo sh -c "echo '+memory' > $CGROUP_ROOT/cgroup.subtree_control" 2>/dev/null
            if [ $? -ne 0 ]; then
                log_error "无法启用内存控制器，无法继续"
                return 1
            else
                log_info "成功启用内存控制器"
            fi
        else
            log_info "内存控制器已启用"
        fi
    else
        log_warn "内存控制器不可用"
    fi
    
    # 启用CPU控制器
    if [[ "$available_controllers" == *"cpu"* ]]; then
        if [[ "$root_subtree_control" != *"+cpu"* ]]; then
            log_info "启用CPU控制器"
            sudo sh -c "echo '+cpu' > $CGROUP_ROOT/cgroup.subtree_control" 2>/dev/null
            if [ $? -ne 0 ]; then
                log_warn "无法启用CPU控制器，CPU限制将不会生效"
            else
                log_info "成功启用CPU控制器"
            fi
        else
            log_info "CPU控制器已启用"
        fi
        
        # 启用cpuset控制器（如果可用）
        if [[ "$available_controllers" == *"cpuset"* ]] && [[ "$root_subtree_control" != *"+cpuset"* ]]; then
            log_info "启用cpuset控制器"
            sudo sh -c "echo '+cpuset' > $CGROUP_ROOT/cgroup.subtree_control" 2>/dev/null
            if [ $? -ne 0 ]; then
                log_warn "无法启用cpuset控制器，CPU核心限制将不会生效"
            else
                log_info "成功启用cpuset控制器"
            fi
        elif [[ "$available_controllers" == *"cpuset"* ]]; then
            log_info "cpuset控制器已启用"
        else
            log_warn "cpuset控制器不可用，无法设置CPU核心限制"
        fi
    else
        log_warn "CPU控制器不可用，无法设置CPU限制"
    fi
    
    # 创建一个限制内存的 cgroup
    if ! create_cgroup "$CGROUP_NAME"; then
        log_error "创建 cgroup 失败"
        rollback
        return 1
    fi
    
    # 设置内存限制
    log_info "设置内存限制为 ${MEMORY_LIMIT_GB}GB"
    
    # 使用与test.sh相同的方式设置内存限制
    if [ -f "$CGROUP_ROOT/$CGROUP_NAME/memory.max" ]; then
        # cgroup v2 接受 32G 格式
        echo "${MEMORY_LIMIT_GB}G" | sudo tee "$CGROUP_ROOT/$CGROUP_NAME/memory.max" >/dev/null || {
            log_error "设置内存限制失败"
            rollback
            return 1
        }
    else
        log_error "找不到memory.max文件"
        rollback
        return 1
    fi
    
    log_info "设置内存限制为 ${MEMORY_LIMIT_GB}GB (${MEMORY_LIMIT_BYTES} 字节)"
    
    # 设置CPU限制
    if [[ "$available_controllers" == *"cpu"* ]]; then
        # 设置CPU核心限制
        if [ -f "$CGROUP_ROOT/$CGROUP_NAME/cpuset.cpus" ]; then
            log_info "设置CPU核心限制为: $cpu_list"
            echo "$cpu_list" | sudo tee "$CGROUP_ROOT/$CGROUP_NAME/cpuset.cpus" >/dev/null || {
                log_warn "设置CPU核心限制失败"
            }
        elif [ -f "$CGROUP_ROOT/$CGROUP_NAME/cpu.max" ]; then
            log_info "设置CPU使用限制"
            # 设置CPU配额，例如使用100%的CPU时间
            echo "max 100000" | sudo tee "$CGROUP_ROOT/$CGROUP_NAME/cpu.max" >/dev/null || {
                log_warn "设置CPU使用限制失败"
            }
        else
            log_warn "找不到CPU限制相关文件，CPU限制将不会生效"
        fi
    else
        log_warn "CPU控制器不可用，无法设置CPU限制"
    fi
    
    # 获取所有 postgres 进程的 PID
    log_info "查找所有 PostgreSQL 进程..."
    local postgres_pids=$(pgrep -u "$PG_USER" postgres 2>/dev/null)
    
    if [ -z "$postgres_pids" ]; then
        log_warn "未找到 PostgreSQL 进程"
    else
        log_info "找到 $(echo "$postgres_pids" | wc -w) 个PostgreSQL进程: $postgres_pids"
        
        # 添加进程到cgroup
        log_info "添加进程到cgroup..."
        local procs_file="$CGROUP_ROOT/$CGROUP_NAME/cgroup.procs"
        
        for pid in $postgres_pids; do
            echo "$pid" | sudo tee "$procs_file" >/dev/null 2>&1
            if [ $? -eq 0 ]; then
                log_info "成功添加进程 $pid 到 cgroup"
            else
                log_warn "无法添加进程 $pid 到 cgroup"
            fi
        done
        
        # 检查cgroup中的进程数量
        local final_count=$(wc -l < "$procs_file" 2>/dev/null || echo 0)
        log_info "cgroup中最终的进程数量: $final_count"
        
        # 如果cgroup中没有进程，尝试使用systemd scope
        if [ "$final_count" -eq 0 ]; then
            log_warn "cgroup中没有进程，尝试使用systemd scope"
            if setup_systemd_scope "$CGROUP_NAME" "$cpu_list"; then
                log_info "成功设置systemd scope"
                
                # 再次检查cgroup中的进程数量
                final_count=$(wc -l < "$procs_file" 2>/dev/null || echo 0)
                log_info "使用systemd scope后cgroup中的进程数量: $final_count"
            else
                log_warn "设置systemd scope失败"
            fi
        fi
    fi
    
    log_info "所有 cgroup 配置成功应用"
    
    return 0
}

# ===========================================
# 信号处理
# ===========================================

# 捕获中断信号
trap cleanup SIGINT SIGTERM SIGHUP

# ===========================================
# 脚本入口
# ===========================================

# 默认参数
CLEAN_MODE=false
MEMORY_LIMIT_GB=32
CPU_CORES=""
AUTO_CPU_COUNT=8

# 帮助信息
show_help() {
    echo "使用方法: $0 [选项]"
    echo "选项:"
    echo "  -v, --verbose         显示详细日志"
    echo "  -l, --log FILE        指定日志文件路径"
    echo "  -c, --clean           清理模式，删除已存在的 cgroup"
    echo "  -m, --memory-limit GB 设置内存限制，单位为 GB (默认: 32GB)"
    echo "  -p, --cpu-cores LIST  设置CPU核心列表 (如 '0,1,2,3')"
    echo "  -n, --cpu-count NUM   设置自动选择的CPU核心数量 (默认: 8)"
    echo "  -u, --pg-user USER    指定PostgreSQL用户名 (默认: postgres)"
    echo "  -g, --cgroup-name NAME 指定cgroup组名 (必须提供)"
    echo "  -h, --help            显示此帮助信息"
    exit 0
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    key="$1"
    case $key in
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        -l|--log)
            LOG_FILE="$2"
            shift 2
            ;;
        -c|--clean)
            CLEAN_MODE=true
            shift
            ;;
        -m|--memory-limit)
            MEMORY_LIMIT_GB="$2"
            shift 2
            ;;
        -p|--cpu-cores)
            CPU_CORES="$2"
            shift 2
            ;;
        -n|--cpu-count)
            AUTO_CPU_COUNT="$2"
            shift 2
            ;;
        -u|--pg-user)
            PG_USER="$2"
            shift 2
            ;;
        -g|--cgroup-name)
            CGROUP_NAME="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            ;;
        *)
            log_error "未知参数: $1"
            echo "使用方法: $0 [-v|--verbose] [-l|--log 日志文件路径] [-c|--clean] [-m|--memory-limit GB]"
            echo "使用 --help 查看完整帮助"
            exit 1
            ;;
    esac
done

# 检查必要参数
if [ -z "$CGROUP_NAME" ]; then
    log_error "必须通过 -g 或 --cgroup-name 指定cgroup组名"
    echo "使用 --help 查看完整帮助"
    exit 1
fi

# 清理模式
if [ "$CLEAN_MODE" = true ]; then
    log_info "清理模式: 删除 $CGROUP_NAME cgroup"
    if [ -d "$CGROUP_ROOT/$CGROUP_NAME" ]; then
        # 确保没有进程在使用 cgroup
        echo "" | tee "$CGROUP_ROOT/$CGROUP_NAME/cgroup.procs" >/dev/null 2>&1
        rmdir "$CGROUP_ROOT/$CGROUP_NAME" 2>/dev/null
        if [ $? -eq 0 ]; then
            log_info "成功删除 $CGROUP_NAME cgroup"
        else
            log_error "删除 $CGROUP_NAME cgroup 失败"
            exit 1
        fi
    else
        log_info "$CGROUP_NAME cgroup 不存在，无需清理"
    fi
    exit 0
fi

# 计算内存限制（转换为字节）
MEMORY_LIMIT_BYTES=$((MEMORY_LIMIT_GB * 1024 * 1024 * 1024))
log_info "内存限制设置为 ${MEMORY_LIMIT_GB}GB (${MEMORY_LIMIT_BYTES} 字节)"

# 执行主函数
main
exit_code=$?

# 如果失败，执行回滚
if [ $exit_code -ne 0 ]; then
    log_error "脚本执行失败，退出码: $exit_code"
    # rollback 已在各个失败点调用
    exit $exit_code
fi

exit 0
