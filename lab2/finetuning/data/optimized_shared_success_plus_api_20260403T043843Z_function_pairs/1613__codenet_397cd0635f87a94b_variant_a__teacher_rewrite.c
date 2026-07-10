/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1613
 * Dataset record id: teacher::codenet_397cd0635f87a94b_variant_a::grounded_direct_v1
 * sample_id: codenet_397cd0635f87a94b_variant_a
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
int accumulate_decay_bins(const int *src, int len, int n, int stride)
{
    if (src == 0 || len <= 0 || n < 0 || stride <= 0) {
        return 0;
    }

    int ret = 0;
    for (int j = 0; j < 10; ++j) {
        int budget = n - j;
        if (budget < 0) {
            break;
        }

        int start = (j * 3) % stride;
        for (int idx = start; idx < len; idx += stride) {
            int x = src[idx];
            if (x > budget) {
                ret += budget;
            } else if (x >= 0) {
                ret += x;
            } else {
                ret -= x;
            }
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_decay_bins(const int *src, int len, int n, int stride)
{
    if (src == 0 || len <= 0 || n < 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    size_t vl = __riscv_vsetvl_e32m1((size_t)len);
    const int step = (int)vl;
    const vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t v_ret = __riscv_vmv_v_x_i32m1(0, vl);
    int ret_tail = 0;

    for (int j = 0; j < 10; ++j) {
        int budget = n - j;
        if (budget < 0) {
            break;
        }

        int start = (j * 3) % stride;
        if (start >= len) {
            continue;
        }

        int count = (len - start + stride - 1) / stride;
        int i = 0;
        for (; i + step <= count; i += step) {
            vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(src + start + i * stride), byte_stride, vl);

            vint32m1_t vnegx = __riscv_vsub_vv_i32m1(v_zero, vx, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vx, vnegx, m_neg, vl);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, budget, vl);
            vint32m1_t vbudget = __riscv_vmv_v_x_i32m1(budget, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vabs, vbudget, m_gt, vl);

            v_ret = __riscv_vadd_vv_i32m1(v_ret, vcontrib, vl);
        }
        for (; i < count; ++i) {
            int idx = start + i * stride;
            int x = src[idx];
            if (x > budget) {
                ret_tail += budget;
            } else if (x >= 0) {
                ret_tail += x;
            } else {
                ret_tail -= x;
            }
        }
    }

    vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(v_ret, v_zero, vl);
    return __riscv_vmv_x_s_i32m1_i32(v_red) + ret_tail;
}
