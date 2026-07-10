/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2617
 * Dataset record id: teacher::codenet_5f342c0cba8653ce_variant_a::grounded_direct_v1
 * sample_id: codenet_5f342c0cba8653ce_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_budgeted_forward_paths(const int *arr, int n, int start, int stride, int budget) {
    if (arr == 0 || n <= 1 || start < 0 || start >= n || stride <= 0 || budget < 0) {
        return 0;
    }

    int total = 0;
    for (int cur = start; cur < n - 1; cur += stride) {
        int acc = 0;
        int prev = *(arr + cur);

        for (int i = cur + stride; i < n; i += stride) {
            int v = *(arr + i);
            int delta = v - prev;

            if (delta >= 0) {
                acc += delta;
            } else {
                acc += (-delta) / 2;
            }

            if (acc <= budget) {
                total += 1;
            } else {
                break;
            }

            prev = v;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_budgeted_forward_paths(const int *arr, int n, int start, int stride, int budget)
{
    if (arr == 0 || n <= 1 || start < 0 || start >= n || stride <= 0 || budget < 0) {
        return 0;
    }

    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int cur = start; cur < n - 1; cur += stride) {
        int first = cur + stride;
        if (first >= n) {
            continue;
        }

        int acc = 0;
        int count = (n - 1 - first) / stride + 1;
        int processed = 0;

        while (processed < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));

            const int *base_cur = arr + first + processed * stride;
            const int *base_prev = base_cur - stride;

            vint32m1_t v_cur = __riscv_vlse32_v_i32m1(base_cur, byte_stride, vl);
            vint32m1_t v_prev = __riscv_vlse32_v_i32m1(base_prev, byte_stride, vl);
            vint32m1_t v_delta = __riscv_vsub_vv_i32m1(v_cur, v_prev, vl);

            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v_delta, 0, vl);
            vint32m1_t v_neg = __riscv_vneg_v_i32m1(v_delta, vl);
            vint32m1_t v_half_neg = __riscv_vsra_vx_i32m1(v_neg, 1, vl);
            vint32m1_t v_cost = __riscv_vmerge_vvm_i32m1(v_delta, v_half_neg, m_neg, vl);

            vint32m1_t v_prefix = v_cost;
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t v_shift = __riscv_vslideup_vx_i32m1(v_zero, v_prefix, off, vl);
                v_prefix = __riscv_vadd_vv_i32m1(v_prefix, v_shift, vl);
            }

            vint32m1_t v_acc = __riscv_vadd_vx_i32m1(v_prefix, acc, vl);
            vbool32_t m_ok = __riscv_vmsle_vx_i32m1_b32(v_acc, budget, vl);
            vbool32_t m_fail = __riscv_vmnot_m_b32(m_ok, vl);
            long first_fail = __riscv_vfirst_m_b32(m_fail, vl);

            if (first_fail < 0) {
                vint32m1_t v_last = __riscv_vslidedown_vx_i32m1(v_prefix, vl - 1, vl);
                int chunk_sum = __riscv_vmv_x_s_i32m1_i32(v_last);
                acc += chunk_sum;
                total += (int)vl;
                processed += (int)vl;
            } else {
                total += (int)first_fail;
                break;
            }
        }
    }

    return total;
}
