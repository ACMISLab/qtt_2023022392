#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
import pandas as pd
import glob

# 目标目录
target_dir = "../QEMU测试"

# 结果数据列表
results = []

# 正则表达式模式
pattern = re.compile(r'^\s*(\d+\.\d+)%\s+(\S+)\s+(\S+)\s+\[(\.|k)\]\s+(.*)$')

# 处理每个txt文件
for txt_file in glob.glob(os.path.join(target_dir, "*.txt")):
    # 从文件名中提取架构和方式
    filename = os.path.basename(txt_file)
    match = re.match(r'(.+?)_(.+?)\.txt', filename)
    if not match:
        print(f"文件名格式不匹配: {filename}，跳过")
        continue
    
    arch, method = match.groups()
    print(f"处理文件: {filename}, 架构: {arch}, 方式: {method}")
    
    # 解析文件内容
    with open(txt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # 跳过注释行和空行
            if line.startswith("#") or not line:
                continue
            
            match = pattern.match(line)
            if match:
                overhead, command, shared_object, symbol_type, symbol = match.groups()
                
                # 添加到结果列表
                results.append({
                    "架构": arch,
                    "方式": method,
                    "函数名": symbol.strip(),
                    "占比": float(overhead)
                })

# 将结果转换为DataFrame
if results:
    df = pd.DataFrame(results)
    
    # 过滤占比小于0.01的数据
    df = df[df['占比'] >= 0.1]
    
    # 过滤函数名以0x开头的数据
    df = df[~df['函数名'].str.startswith('0x')]
    
    # 按架构、方式和占比排序
    df = df.sort_values(by=["架构", "方式", "占比"], ascending=[True, True, False])
    
    # 保存到CSV
    output_file = os.path.join(target_dir, "性能分析结果.csv")
    df.to_csv(output_file, index=False, encoding="utf-8-sig")  # 使用BOM标记确保Excel正确显示中文
    
    print(f"成功处理 {len(df)} 条数据记录")
    print(f"结果已保存到 {output_file}")
else:
    print("未找到任何数据")
