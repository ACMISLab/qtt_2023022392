#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
import os

# 读取CSV文件
csv_path = "性能分析结果.csv"
df = pd.read_csv(csv_path)

# 定义函数分类
function_categories = {
    # 运算（Compute）
    "运算": [
        "float32_muladd", "float32_sub", "float32_add", "float32_mul", "float32_hs_compare",
        "helper_vfp_muladds", "helper_vfp_subs", "helper_vfp_cmpes_a64", "helper_vfmacc_vv_w", "helper_vfsub_vv_w", 
        "helper_vsetvl", "helper_set_rounding_mode", "helper_fmadd_s", 
        "helper_fadd_s", "helper_fsub_s", "helper_fle_s", "helper_flt_s",
        "helper_addps_ymm", "helper_mulps_ymm", "helper_subps_ymm", "helper_addps_xmm",
        "helper_cc_compute_all", "helper_cc_compute_c", "helper_comiss", "helper_crc32",
        "helper_addss", "helper_mulss", "helper_subss", "helper_blendvps_xmm", "helper_cmpnltss"
    ],
    
    # 内存管理（Memory Management）
    "内存管理": [
        "get_phys_addr_nogpc", "get_phys_addr", "cpu_physical_memory_get_dirty.constprop.0",
        "probe_access_internal", "probe_access_full_mmu", "mmu_lookup", "mmu_lookup1",
        "address_space_translate_internal", "address_space_translate_for_iotlb", 
        "S1_ptw_translate", "tlb_set_page_full", "tlb_flush_vtlb_page_mask_locked",
        "victim_tlb_hit", "change_protection_range", "granule_protection_check","effective_load.isra.41",
        "get_page_addr_code_hostp", "memory_region_get_ram_ptr", "qemu_ram_block_from_host",
        "qemu_ram_addr_from_host_nofail", "do_ld_8", "do_ld4_mmu", "do_ld16_mmu", "do_ld1_mmu",
        "find_next_bit", "g_hash_table_lookup", "riscv_env_mmu_index", "riscv_cpu_mmu_index",
        "pmp_hart_has_privs", "get_physical_address", "address_space_ldq", "lde_w", "lde_b", 
        "riscv_cpu_tlb_fill", "cpu_ldl_le_data_ra", "cpu_ldsb_data_ra", "cpu_stb_data_ra","helper_vle32_v",
        "helper_stb_mmu", "mmu_translate", "aa64_va_parameters", "arm_cpu_tlb_fill", "vext_ldst_us", "vext_set_elems_1s"
    ],
    
    # 翻译块管理（Translation‑Block Management）
    "翻译块管理": [
        "helper_lookup_tb_ptr", "tb_htable_lookup", "tb_lookup_cmp", "cpu_get_tb_cpu_state",
        "regime_translation_disabled", "tcg_flush_jmp_cache", "flatview_do_translate.isra.0","rebuild_hflags_a64"
    ],
    
    # 其他（Others）
    "其他": [
        "qht_lookup_custom", "gic_update_internal", "helper_access_check_cp_reg", 
        "object_dynamic_cast_assert", "__fget", "fput", "enqueue_entity", "dequeue_entity", 
        "resched_curr", "update_curr", "update_cfs_shares", "futex_wake", "get_ptr_rcu_reader",
        "_raw_spin_lock", "_raw_spin_lock_irqsave", "_raw_spin_unlock_irqrestore", 
        "arm_cpu_set_irq", "arm_hcr_el2_eff_secstate", "arm_security_space_below_el3", 
        "cpu_exec_loop", "try_to_wake_up", "cpu_asidx_from_attrs", "qemu_plugin_vcpu_mem_cb",
        "smp_call_function_many", "do_sys_poll", "qemu_mutex_lock_impl"
    ]
}

# 为每个函数分配类别
def categorize_function(func_name):
    for category, functions in function_categories.items():
        if func_name in functions:
            return category
    return "未分类"

# 添加类别列
df["类别"] = df["函数名"].apply(categorize_function)

# 找出未分类的函数并打印
unclassified = df[df["类别"] == "未分类"]["函数名"].unique()
if len(unclassified) > 0:
    print("发现未分类函数:")
    for func in unclassified:
        print(f"  - {func}")
    print(f"共有 {len(unclassified)} 个未分类函数\n")

# 计算每个架构+方式组合下各类别的总占比
category_stats = df.groupby(["架构", "方式", "类别"])["占比"].sum().reset_index()

# 计算各架构下的类别占比
print("各架构下的类别占比:")
for arch in df["架构"].unique():
    print(f"\n架构: {arch}")
    for method in df["方式"].unique():
        arch_method_data = category_stats[(category_stats["架构"] == arch) & 
                                         (category_stats["方式"] == method)]
        
        # 计算总占比
        total = arch_method_data["占比"].sum()
        
        print(f"  方式: {method} (总占比: {total:.2f}%)")
        
        # 按占比降序排列
        arch_method_data = arch_method_data.sort_values(by="占比", ascending=False)
        
        for _, row in arch_method_data.iterrows():
            category = row["类别"]
            percentage = row["占比"]
            proportion = (percentage / total) * 100 if total > 0 else 0
            print(f"    - {category}: {percentage:.2f}% (占总比的 {proportion:.2f}%)")

# 保存带有类别的完整数据
output_file = "性能分析结果_带类别.csv"
df.to_csv(output_file, index=False, encoding="utf-8-sig")
print(f"\n带类别的详细结果已保存到 {output_file}")

# 创建简化的占比统计CSV
# 准备数据
summary_data = []

for arch in df["架构"].unique():
    for method in df["方式"].unique():
        arch_method_data = category_stats[(category_stats["架构"] == arch) & 
                                     (category_stats["方式"] == method)]
        
        # 按类别汇总数据
        compute_pct = arch_method_data[arch_method_data["类别"] == "运算"]["占比"].sum() if "运算" in arch_method_data["类别"].values else 0
        memory_pct = arch_method_data[arch_method_data["类别"] == "内存管理"]["占比"].sum() if "内存管理" in arch_method_data["类别"].values else 0
        tb_pct = arch_method_data[arch_method_data["类别"] == "翻译块管理"]["占比"].sum() if "翻译块管理" in arch_method_data["类别"].values else 0
        others_pct = arch_method_data[arch_method_data["类别"] == "其他"]["占比"].sum() if "其他" in arch_method_data["类别"].values else 0
        unclassified_pct = arch_method_data[arch_method_data["类别"] == "未分类"]["占比"].sum() if "未分类" in arch_method_data["类别"].values else 0
        
        # 计算总占比
        total_pct = arch_method_data["占比"].sum()
        
        # 添加到统计数据
        summary_data.append({
            "架构": arch,
            "方式": method,
            "计算占比": compute_pct,
            "内存相关操作占比": memory_pct,
            "翻译块管理占比": tb_pct,
            "其他占比": others_pct,
            "未分类占比": unclassified_pct,
            "总占比": total_pct
        })

# 创建数据帧并保存
summary_df = pd.DataFrame(summary_data)
summary_output_file = "性能分析统计.csv"
summary_df.to_csv(summary_output_file, index=False, encoding="utf-8-sig")
print(f"占比统计数据已保存到 {summary_output_file}")
