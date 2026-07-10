/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2580
 * Dataset record id: teacher::codenet_5d4d9e9b8559e944_variant_a::grounded_direct_v1
 * sample_id: codenet_5d4d9e9b8559e944_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int select_compact_profit_stride(int *profit, int *units, int low, int high, int stride, long long *selected_profit_sum) {
    if (!profit || !units || low < 0 || high < low || stride <= 0) {
        if (selected_profit_sum) {
            *selected_profit_sum = 0;
        }
        return low;
    }

    int pivot_profit = profit[high];
    int pivot_units = units[high];
    int write = low;
    long long sum = 0;

    for (int read = low; read < high; read += stride) {
        long long lhs = (long long)profit[read] * (long long)pivot_units;
        long long rhs = (long long)pivot_profit * (long long)units[read];

        if (lhs <= rhs || ((((read - low) / stride) & 1) && profit[read] < pivot_profit)) {
            int tp = profit[write];
            int tu = units[write];
            profit[write] = profit[read];
            units[write] = units[read];
            profit[read] = tp;
            units[read] = tu;
            sum += profit[write];
            write++;
        } else if (units[read] > 1) {
            units[read] -= 1;
        }
    }

    int tp = profit[write];
    int tu = units[write];
    profit[write] = profit[high];
    units[write] = units[high];
    profit[high] = tp;
    units[high] = tu;
    sum += profit[write];

    if (selected_profit_sum) {
        *selected_profit_sum = sum;
    }
    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_compact_profit_stride(int *profit, int *units, int low, int high, int stride, long long *selected_profit_sum)
{
    if (!profit || !units || low < 0 || high < low || stride <= 0) {
        if (selected_profit_sum) {
            *selected_profit_sum = 0;
        }
        return low;
    }

    int pivot_profit = profit[high];
    int pivot_units = units[high];
    int write = low;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int read = low;
    int iter = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(high - low + 1));
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    while (read < high) {
        int remaining = ((high - read - 1) / stride) + 1;
        int safe_limit = read + stride - write;
        if (safe_limit < 1) {
            safe_limit = 1;
        }

        int run = remaining;
        if (run > safe_limit) {
            run = safe_limit;
        }
        if (run > (int)vlmax) {
            run = (int)vlmax;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)run);
        int vl_i = (int)vl;

        vint32m1_t vprofit = __riscv_vlse32_v_i32m1(profit + read, byte_stride, vl);
        vint32m1_t vunits = __riscv_vlse32_v_i32m1(units + read, byte_stride, vl);

        vint64m2_t profit64 = __riscv_vsext_vf2_i64m2(vprofit, vl);
        vint64m2_t units64 = __riscv_vsext_vf2_i64m2(vunits, vl);
        vint64m2_t lhs = __riscv_vmul_vx_i64m2(profit64, (int64_t)pivot_units, vl);
        vint64m2_t rhs = __riscv_vmul_vx_i64m2(units64, (int64_t)pivot_profit, vl);

        vbool32_t m_lt = __riscv_vmslt_vv_i64m2_b32(lhs, rhs, vl);
        vbool32_t m_eq = __riscv_vmseq_vv_i64m2_b32(lhs, rhs, vl);
        vbool32_t m_le = __riscv_vmor_mm_b32(m_lt, m_eq, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t viter = __riscv_vadd_vx_u32m1(vid, (uint32_t)iter, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(viter, 1u, vl);
        vbool32_t m_odd = __riscv_vmseq_vx_u32m1_b32(vpar, 1u, vl);

        vbool32_t m_p_lt = __riscv_vmslt_vx_i32m1_b32(vprofit, pivot_profit, vl);
        vbool32_t m_odd_lt = __riscv_vmand_mm_b32(m_odd, m_p_lt, vl);
        vbool32_t m_sel = __riscv_vmor_mm_b32(m_le, m_odd_lt, vl);

        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t vaddend = __riscv_vmerge_vvm_i64m2(vzero64, profit64, m_sel, vl);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vaddend, vl);

        int word_count = (vl_i + 63) >> 6;
        unsigned long long bitbuf[word_count];
        __riscv_vsm_v_b32((unsigned char *)bitbuf, m_sel, vl);

        for (int j = 0; j < vl_i; ++j) {
            int idx = read + j * stride;
            if ((bitbuf[(unsigned)j >> 6] >> (j & 63)) & 1ULL) {
                int tp = profit[write];
                int tu = units[write];
                int pval = profit[idx];
                int uval = units[idx];
                profit[write] = pval;
                units[write] = uval;
                profit[idx] = tp;
                units[idx] = tu;
                write++;
            } else {
                int uval = units[idx];
                if (uval > 1) {
                    units[idx] = uval - 1;
                }
            }
        }

        read += vl_i * stride;
        iter += vl_i;
    }

    {
        int tp = profit[write];
        int tu = units[write];
        profit[write] = profit[high];
        units[write] = units[high];
        profit[high] = tp;
        units[high] = tu;
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero1, vlmax);
    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum) + (long long)profit[write];

    if (selected_profit_sum) {
        *selected_profit_sum = sum;
    }
    return write;
}
