/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6953
 * Dataset record id: teacher::codenet_8cf6381205d40372_variant_a::grounded_direct_v1
 * sample_id: codenet_8cf6381205d40372_variant_a
 * split: val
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
int rebalance_masked_stride(const int *src, int *dst, int n, int stride, unsigned int mask) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int left_vals[10];
    int right_vals[10];
    int left_count = 0;
    int right_count = 0;

    for (int k = 0; k < 10; ++k) {
        int idx = k * stride;
        if (idx >= n) {
            break;
        }
        int v = src[idx];
        if (((mask >> k) & 1u) != 0u) {
            left_vals[left_count++] = v;
        } else {
            right_vals[right_count++] = v;
        }
    }

    int left_sum = 0;
    for (int i = 0; i < left_count; ++i) {
        left_sum += left_vals[i];
    }

    int right_sum = 0;
    for (int i = 0; i < right_count; ++i) {
        right_sum += right_vals[i];
    }

    int left_ref = (left_count > 0) ? (left_sum / left_count) : 0;
    int right_ref = (right_count > 0) ? (right_sum / right_count) : 0;
    int base_ref = (left_ref + right_ref) / 2;

    int changed = 0;
    for (int i = 0; i < n; ++i) {
        int target = base_ref;
        if (i % stride == 0) {
            int bit_pos = (i / stride) % 10;
            target = (((mask >> bit_pos) & 1u) != 0u) ? left_ref : right_ref;
        }

        int v = src[i];
        int out = v;
        if (out > target) {
            out -= (out - target + 1) / 2;
        } else if (out < target) {
            out += (target - out + 2) / 3;
        }

        dst[i] = out;
        if (out != v) {
            ++changed;
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_masked_stride(const int *src, int *dst, int n, int stride, unsigned int mask)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int left_vals[10];
    int right_vals[10];
    int left_count = 0;
    int right_count = 0;

    for (int k = 0; k < 10; ++k) {
        int idx = k * stride;
        if (idx >= n) {
            break;
        }
        int v = src[idx];
        if (((mask >> k) & 1u) != 0u) {
            left_vals[left_count++] = v;
        } else {
            right_vals[right_count++] = v;
        }
    }

    int left_sum = 0;
    for (int i = 0; i < left_count; ++i) {
        left_sum += left_vals[i];
    }

    int right_sum = 0;
    for (int i = 0; i < right_count; ++i) {
        right_sum += right_vals[i];
    }

    int left_ref = (left_count > 0) ? (left_sum / left_count) : 0;
    int right_ref = (right_count > 0) ? (right_sum / right_count) : 0;
    int base_ref = (left_ref + right_ref) / 2;

    int i = 0;
    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vbase = __riscv_vmv_v_x_i32m1(base_ref, vl);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

    for (; i + (int)vl <= n; i += (int)vl) {
        vint32m1_t vs = __riscv_vle32_v_i32m1(src + i, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vs, base_ref, vl);
        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vs, base_ref, vl);
        vbool32_t m_gt = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_lt, vl),
                                              __riscv_vmnot_m_b32(m_eq, vl), vl);

        vint32m1_t diff_gt = __riscv_vsub_vx_i32m1(vs, base_ref, vl);
        diff_gt = __riscv_vadd_vx_i32m1(diff_gt, 1, vl);
        vint32m1_t adj_gt = __riscv_vsra_vx_i32m1(diff_gt, 1, vl);
        vint32m1_t out_gt = __riscv_vsub_vv_i32m1(vs, adj_gt, vl);

        vint32m1_t diff_lt = __riscv_vsub_vv_i32m1(vbase, vs, vl);
        diff_lt = __riscv_vadd_vx_i32m1(diff_lt, 2, vl);
        vint32m1_t inc_lt = __riscv_vdiv_vx_i32m1(diff_lt, 3, vl);
        vint32m1_t out_lt = __riscv_vadd_vv_i32m1(vs, inc_lt, vl);

        vint32m1_t out = vs;
        out = __riscv_vmerge_vvm_i32m1(out, out_gt, m_gt, vl);
        out = __riscv_vmerge_vvm_i32m1(out, out_lt, m_lt, vl);

        __riscv_vse32_v_i32m1(dst + i, out, vl);

        vbool32_t m_diff = __riscv_vmsne_vv_i32m1_b32(out, vs, vl);
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(0, vl);
        ones = __riscv_vmerge_vxm_i32m1(ones, 1, m_diff, vl);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, ones, vl);
    }

    int changed = 0;
    {
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t sum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, z, vl);
        changed = __riscv_vmv_x_s_i32m1_i32(sum);
    }

    for (; i < n; ++i) {
        int v = src[i];
        int out = v;
        if (out > base_ref) {
            out -= (out - base_ref + 1) / 2;
        } else if (out < base_ref) {
            out += (base_ref - out + 2) / 3;
        }
        dst[i] = out;
        if (out != v) {
            ++changed;
        }
    }

    for (int i = 0; i < n; i += stride) {
        int bit_pos = (i / stride) % 10;
        int target = (((mask >> bit_pos) & 1u) != 0u) ? left_ref : right_ref;

        int v = src[i];
        int out = v;
        if (out > target) {
            out -= (out - target + 1) / 2;
        } else if (out < target) {
            out += (target - out + 2) / 3;
        }

        int prev = dst[i];
        if (prev != v) {
            --changed;
        }
        if (out != v) {
            ++changed;
        }
        dst[i] = out;
    }

    return changed;
}
