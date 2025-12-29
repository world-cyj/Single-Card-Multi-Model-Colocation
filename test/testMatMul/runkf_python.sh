#!/bin/bash

# Python 版本的资源限制测试脚本
# 功能：自动化测试NPU资源限制和空分复用效果（Python版本）

set -e  # 遇到错误立即退出

PROGRAM_NAME="python3"
SCRIPT_NAME="force_resource_limit_test.py"
RESULTS_DIR="test_results_python_$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$RESULTS_DIR/test.log"

# 创建结果目录
mkdir -p "$RESULTS_DIR"

# 下面再开始写日志
echo "[$(date '+%H:%M:%S')] 开始NPU空分复用自动化测试 (Python版本)" | tee -a "$LOG_FILE"

# 测试参数
ITERATIONS=100
CUBE_LIMIT_50=10
VECTOR_LIMIT_50=20

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 日志函数
log() {
    echo "[$(date '+%H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

log_colored() {
    echo -e "${2}[$(date '+%H:%M:%S')] $1${NC}" | tee -a "$LOG_FILE"
}

# 检查脚本是否存在
check_script() {
    if [ ! -f "$SCRIPT_NAME" ]; then
        log_colored "错误: 找不到脚本文件 $SCRIPT_NAME" $RED
        log_colored "请确保脚本在当前目录" $YELLOW
        exit 1
    fi
}

# 创建结果目录
setup_results_dir() {
    mkdir -p "$RESULTS_DIR"
    log_colored "创建结果目录: $RESULTS_DIR" $BLUE
}

# 解析性能数据
parse_performance() {
    local log_file=$1
    local avg_time=$(grep "Average time per iteration" "$log_file" | tail -1 | grep -o '[0-9]*\.[0-9]*' | head -1)
    local total_time=$(grep "Time taken:" "$log_file" | tail -1 | grep -o '[0-9]*\.[0-9]*' | head -1)
    
    if [ -z "$avg_time" ] || [ -z "$total_time" ]; then
        echo "ERROR ERROR"
    else
        echo "$avg_time $total_time"
    fi
}

# 基准测试 - 无资源限制
run_baseline_test() {
    log_colored "=== 步骤1: 基准测试 (无资源限制) ===" $GREEN
    
    local baseline_log="$RESULTS_DIR/baseline.log"
    
    log "开始基准测试..."
    timeout 600s $PROGRAM_NAME $SCRIPT_NAME baseline --iterations $ITERATIONS 2>&1 | tee "$baseline_log" || {
        log_colored "基准测试超时或失败" $RED
        return 1
    }
    
    local result=$(parse_performance "$baseline_log")
    local baseline_avg=$(echo $result | cut -d' ' -f1)
    local baseline_total=$(echo $result | cut -d' ' -f2)
    
    if [ "$baseline_avg" = "ERROR" ]; then
        log_colored "无法解析基准测试性能数据" $RED
        return 1
    fi
    
    echo "$baseline_avg" > "$RESULTS_DIR/baseline_avg.txt"
    echo "$baseline_total" > "$RESULTS_DIR/baseline_total.txt"
    
    log_colored "基准测试完成 - 平均时间: ${baseline_avg}ms, 总时间: ${baseline_total}ms" $BLUE
    return 0
}

# 单进程50%资源限制测试
run_single_limited_test() {
    log_colored "=== 步骤2: 单进程50%资源限制测试 ===" $GREEN
    
    local single_log="$RESULTS_DIR/single_limited.log"
    
    log "开始单进程50%资源限制测试..."
    timeout 900s $PROGRAM_NAME $SCRIPT_NAME single_limited_50 --iterations $ITERATIONS 2>&1 | tee "$single_log" || {
        log_colored "单进程限制测试超时或失败" $RED
        return 1
    }
    
    local result=$(parse_performance "$single_log")
    local single_avg=$(echo $result | cut -d' ' -f1)
    local single_total=$(echo $result | cut -d' ' -f2)
    
    if [ "$single_avg" = "ERROR" ]; then
        log_colored "无法解析单进程限制测试性能数据" $RED
        return 1
    fi
    
    echo "$single_avg" > "$RESULTS_DIR/single_limited_avg.txt"
    echo "$single_total" > "$RESULTS_DIR/single_limited_total.txt"
    
    log_colored "单进程限制测试完成 - 平均时间: ${single_avg}ms, 总时间: ${single_total}ms" $BLUE
    return 0
}

# 并行测试 - 关键函数
run_parallel_test() {
    log_colored "=== 步骤3: 并行测试 (空分复用验证) ===" $GREEN
    
    local proc1_log="$RESULTS_DIR/parallel_proc1.log"
    local proc2_log="$RESULTS_DIR/parallel_proc2.log"
    
    log "开始并行测试..."
    log "启动进程1和进程2，各使用50%资源..."
    
    # 记录开始时间
    local start_time=$(date +%s.%3N)
    
    # 同时启动两个进程
    timeout 1200s $PROGRAM_NAME $SCRIPT_NAME parallel_proc1 --cube-limit $CUBE_LIMIT_50 --vector-limit $VECTOR_LIMIT_50 --iterations $ITERATIONS > "$proc1_log" 2>&1 &
    local pid1=$!
    
    timeout 1200s $PROGRAM_NAME $SCRIPT_NAME parallel_proc2 --cube-limit $CUBE_LIMIT_50 --vector-limit $VECTOR_LIMIT_50 --iterations $ITERATIONS > "$proc2_log" 2>&1 &
    local pid2=$!
    
    log "进程1 PID: $pid1"
    log "进程2 PID: $pid2"
    
    # 等待两个进程完成
    local proc1_success=false
    local proc2_success=false
    
    if wait $pid1; then
        log_colored "进程1完成" $GREEN
        proc1_success=true
    else
        log_colored "进程1失败或超时" $RED
    fi
    
    if wait $pid2; then
        log_colored "进程2完成" $GREEN
        proc2_success=true
    else
        log_colored "进程2失败或超时" $RED
    fi
    
    # 记录结束时间
    local end_time=$(date +%s.%3N)
    local parallel_total_time=$(echo "$end_time - $start_time" | bc -l)
    local parallel_total_time_ms=$(echo "$parallel_total_time * 1000" | bc -l | cut -d'.' -f1)
    
    echo "$parallel_total_time_ms" > "$RESULTS_DIR/parallel_total_time.txt"
    
    if [ "$proc1_success" = true ] && [ "$proc2_success" = true ]; then
        log_colored "并行测试成功完成！总耗时: ${parallel_total_time_ms}ms" $GREEN
        
        # 解析各进程性能
        local proc1_result=$(parse_performance "$proc1_log")
        local proc2_result=$(parse_performance "$proc2_log")
        
        local proc1_avg=$(echo $proc1_result | cut -d' ' -f1)
        local proc2_avg=$(echo $proc2_result | cut -d' ' -f1)
        
        echo "$proc1_avg" > "$RESULTS_DIR/proc1_avg.txt"
        echo "$proc2_avg" > "$RESULTS_DIR/proc2_avg.txt"
        
        log "进程1平均时间: ${proc1_avg}ms"
        log "进程2平均时间: ${proc2_avg}ms"
        
        return 0
    else
        log_colored "并行测试失败" $RED
        return 1
    fi
}

# 计算和分析结果
analyze_results() {
    log_colored "=== 步骤4: 结果分析 ===" $GREEN
    
    # 读取所有结果
    local baseline_avg=$(cat "$RESULTS_DIR/baseline_avg.txt" 2>/dev/null || echo "0")
    local single_avg=$(cat "$RESULTS_DIR/single_limited_avg.txt" 2>/dev/null || echo "0")
    local parallel_total=$(cat "$RESULTS_DIR/parallel_total_time.txt" 2>/dev/null || echo "0")
    local single_total=$(cat "$RESULTS_DIR/single_limited_total.txt" 2>/dev/null || echo "0")
    local proc1_avg=$(cat "$RESULTS_DIR/proc1_avg.txt" 2>/dev/null || echo "0")
    local proc2_avg=$(cat "$RESULTS_DIR/proc2_avg.txt" 2>/dev/null || echo "0")
    
    # 创建结果报告
    local report_file="$RESULTS_DIR/analysis_report.txt"
    
    {
        echo "============================================"
        echo "NPU 空分复用测试结果分析报告 (Python版本)"
        echo "测试时间: $(date)"
        echo "============================================"
        echo ""
        
        echo "1. 基础性能数据："
        echo "   基准测试 (无限制):     ${baseline_avg} ms/iteration"
        echo "   单进程50%资源限制:     ${single_avg} ms/iteration"
        echo "   单进程50%总时间:       ${single_total} ms"
        echo ""
        
        echo "2. 并行测试数据："
        echo "   进程1平均时间:         ${proc1_avg} ms/iteration"
        echo "   进程2平均时间:         ${proc2_avg} ms/iteration"
        echo "   并行执行总时间:        ${parallel_total} ms"
        echo ""
        
        echo "3. 性能对比分析："
        
        # 计算性能比率
        if [ $(echo "$baseline_avg > 0" | bc -l) -eq 1 ] && [ $(echo "$single_avg > 0" | bc -l) -eq 1 ]; then
            local limit_ratio=$(echo "scale=2; $single_avg / $baseline_avg" | bc -l)
            local limit_performance=$(echo "scale=1; 100 / $limit_ratio" | bc -l)
            echo "   资源限制性能保持:      ${limit_performance}% (${limit_ratio}x slower)"
        fi
        
        # 空分复用效率分析
        if [ $(echo "$single_total > 0" | bc -l) -eq 1 ] && [ $(echo "$parallel_total > 0" | bc -l) -eq 1 ]; then
            local serial_time=$(echo "scale=0; $single_total * 2" | bc -l)  # 两个任务串行执行时间
            local speedup=$(echo "scale=2; $serial_time / $parallel_total" | bc -l)
            local efficiency=$(echo "scale=1; $speedup * 50" | bc -l)  # 相对于双倍资源的效率
            
            echo "   串行执行预估时间:      ${serial_time} ms (两个50%资源任务)"
            echo "   并行执行实际时间:      ${parallel_total} ms"
            echo "   空分复用加速比:        ${speedup}x"
            echo "   空分复用效率:          ${efficiency}%"
            echo ""
            
            # 判断空分复用是否成功
            if [ $(echo "$speedup > 1.5" | bc -l) -eq 1 ]; then
                echo "4. 结论: ✅ 空分复用成功！"
                echo "   - 并行执行显著快于串行执行"
                echo "   - NPU资源限制功能正常工作"
                echo "   - 两进程成功实现资源隔离和并行计算"
            elif [ $(echo "$speedup > 1.2" | bc -l) -eq 1 ]; then
                echo "4. 结论: ⚠️  空分复用部分成功"
                echo "   - 存在一定的并行加速效果"
                echo "   - 可能存在资源竞争或调度开销"
            else
                echo "4. 结论: ❌ 空分复用效果不明显"
                echo "   - 并行执行优势不明显"
                echo "   - 可能存在硬件限制或配置问题"
            fi
        fi
        
    } | tee "$report_file"
    
    log_colored "分析报告已保存到: $report_file" $BLUE
}

# 清理函数
cleanup() {
    log "清理进程..."
    pkill -f "$SCRIPT_NAME" 2>/dev/null || true
    sleep 2
}

# 主函数
main() {
    trap cleanup EXIT INT TERM
    
    log_colored "开始NPU空分复用自动化测试 (Python版本)" $GREEN
    log_colored "脚本: $SCRIPT_NAME" $BLUE
    
    check_script
    setup_results_dir
    
    # 执行测试流程
    if run_baseline_test; then
        if run_single_limited_test; then
            if run_parallel_test; then
                analyze_results
                log_colored "所有测试完成！结果保存在: $RESULTS_DIR" $GREEN
            else
                log_colored "并行测试失败" $RED
                exit 1
            fi
        else
            log_colored "单进程限制测试失败" $RED
            exit 1
        fi
    else
        log_colored "基准测试失败" $RED
        exit 1
    fi
}

# 帮助信息
show_help() {
    echo "NPU空分复用自动化测试脚本 (Python版本)"
    echo ""
    echo "使用方法:"
    echo "  $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -h, --help     显示帮助信息"
    echo "  -s, --script   指定Python脚本路径 (默认: ./force_resource_limit_test.py)"
    echo ""
    echo "示例:"
    echo "  $0                                    # 使用默认设置运行测试"
    echo "  $0 -s ./my_test_script.py            # 指定脚本文件"
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_help
            exit 0
            ;;
        -s|--script)
            SCRIPT_NAME="$2"
            shift 2
            ;;
        *)
            log_colored "未知参数: $1" $RED
            show_help
            exit 1
            ;;
    esac
done

# 执行主函数
main

