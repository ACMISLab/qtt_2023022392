/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2035
 * Dataset record id: teacher::codenet_4969d3efb283ebaf_variant_a::grounded_direct_v1
 * sample_id: codenet_4969d3efb283ebaf_variant_a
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
long long smooth_desc_stride(int *data, int n, int stride, int passes) {
    if (!data || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (passes < 1) {
        passes = 1;
    }

    for (int p = 0; p < passes; ++p) {
        int changed = 0;
        for (int i = 0; i + stride < n; ++i) {
            int *left = data + i;
            int *right = left + stride;
            if (*left < *right) {
                int tmp = *left;
                *left = *right;
                *right = tmp;
                changed = 1;
            } else {
                long long gap = (long long)(*left) - (long long)(*right);
                if (gap > 64) {
                    *left -= (int)(gap / 8);
                    changed = 1;
                }
            }
        }
        if (!changed) {
            break;
        }
    }

    long long weighted_sum = 0;
    for (int i = 0; i < n; ++i) {
        weighted_sum += (long long)data[i] * (long long)(i + 1);
    }
    return weighted_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long smooth_desc_stride(int *data, int n, int stride, int passes)
{
    if (!data || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (passes < 1) {
        passes = 1;
    }

    int pair_count = n - stride;
    for (int p = 0; p < passes; ++p) {
        int changed = 0;

        for (int i = 0; i < pair_count; ) {
            size_t remaining = (size_t)(pair_count - i);
            size_t chunk = remaining < (size_t)stride ? remaining : (size_t)stride;
            size_t vl = __riscv_vsetvl_e32m1(chunk);

            vint32m1_t vleft = __riscv_vle32_v_i32m1(data + i, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(data + i + stride, vl);

            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vleft, vright, vl);
            vint32m1_t left_swapped = __riscv_vmerge_vvm_i32m1(vleft, vright, m_lt, vl);
            vint32m1_t right_swapped = __riscv_vmerge_vvm_i32m1(vright, vleft, m_lt, vl);

            vint64m2_t vleft64 = __riscv_vsext_vf2_i64m2(vleft, vl);
            vint64m2_t vright64 = __riscv_vsext_vf2_i64m2(vright, vl);
            vint64m2_t vgap64 = __riscv_vsub_vv_i64m2(vleft64, vright64, vl);
            vbool32_t m_gap = __riscv_vmsgt_vx_i64m2_b32(vgap64, 64, vl);
            vint32m1_t vdec = __riscv_vnsra_wx_i32m1(vgap64, 3, vl);
            vint32m1_t left_adjusted = __riscv_vsub_vv_i32m1(vleft, vdec, vl);

            vint32m1_t left_final = __riscv_vmerge_vvm_i32m1(left_swapped, left_adjusted, m_gap, vl);

            __riscv_vse32_v_i32m1(data + i, left_final, vl);
            __riscv_vse32_v_i32m1(data + i + stride, right_swapped, vl);

            changed = 1;
            i += (int)vl;
        }

        if (!changed) {
            break;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vdata32 = __riscv_vle32_v_i32m1((const int32_t *)(data + i), vl);
        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vid_u = __riscv_vadd_vx_u32m1(vid_u, (uint32_t)(i + 1), vl);
        vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);

        vint64m2_t vdata64 = __riscv_vsext_vf2_i64m2(vdata32, vl);
        vint64m2_t vid64 = __riscv_vsext_vf2_i64m2(vid_i, vl);
        vint64m2_t vprod = __riscv_vmul_vv_i64m2(vdata64, vid64, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);

        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t tmp[1];
    __riscv_vse64_v_i64m1(tmp, vsum, 1);
    return (long long)tmp[0];
}
