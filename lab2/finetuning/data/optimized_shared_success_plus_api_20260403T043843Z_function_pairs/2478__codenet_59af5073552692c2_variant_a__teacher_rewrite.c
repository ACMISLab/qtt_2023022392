/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2478
 * Dataset record id: teacher::codenet_59af5073552692c2_variant_a::grounded_direct_v1
 * sample_id: codenet_59af5073552692c2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int reduce_strided_balance(const int *values, const int *upper_a, const int *upper_b, int n, int stride) {
    if (values == 0 || upper_a == 0 || upper_b == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    for (int lane = 0; lane < stride; ++lane) {
        int lane_score = 0;
        for (int idx = lane; idx < n; idx += stride) {
            int cap = (upper_a[idx] < upper_b[idx]) ? upper_a[idx] : upper_b[idx];
            int v = values[idx];

            if (v < cap) {
                lane_score += (cap - v);
            } else if (v > cap) {
                lane_score -= (v - cap) / 2;
            }
        }

        if (lane_score > 0) {
            total += lane_score;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_balance(const int *values, const int *upper_a, const int *upper_b, int n, int stride)
{
    if (values == 0 || upper_a == 0 || upper_b == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int lane = 0; lane < stride; ++lane) {
        int lane_count = (n - lane + stride - 1) / stride;
        if (lane_count <= 0) {
            continue;
        }

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)lane_count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < lane_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_count - i));

            const int *v_ptr = values + lane + i * stride;
            const int *a_ptr = upper_a + lane + i * stride;
            const int *b_ptr = upper_b + lane + i * stride;

            vint32m1_t vv = __riscv_vlse32_v_i32m1((const int32_t *)v_ptr, byte_stride, vl);
            vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)a_ptr, byte_stride, vl);
            vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)b_ptr, byte_stride, vl);

            vint32m1_t vcap = __riscv_vmin_vv_i32m1(va, vb, vl);

            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vv, vcap, vl);
            vbool32_t m_gt = __riscv_vmslt_vv_i32m1_b32(vcap, vv, vl);

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, __riscv_vsub_vv_i32m1(vcap, vv, vl), m_lt, vl);
            vint32m1_t vsub = __riscv_vmerge_vvm_i32m1(vzero, __riscv_vsra_vx_i32m1(__riscv_vsub_vv_i32m1(vv, vcap, vl), 1, vl), m_gt, vl);
            vint32m1_t vterm = __riscv_vsub_vv_i32m1(vadd, vsub, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vterm, vl);
            i += (int)vl;
        }

        int32_t lane_buf[1];
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        __riscv_vse32_v_i32m1(lane_buf, vred, (size_t)1);
        int lane_score = (int)lane_buf[0];

        if (lane_score > 0) {
            total += lane_score;
        }
    }

    return total;
}
