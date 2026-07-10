/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2669
 * Dataset record id: teacher::codenet_6227b634e97261ea_variant_a::grounded_direct_v1
 * sample_id: codenet_6227b634e97261ea_variant_a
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
int transform_grid_stride(const int *grid, int n, int m, int stride, int *result, int *onesRows) {
    if (grid == 0 || result == 0 || onesRows == 0 || n <= 0 || m <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int fully_one_rows = 0;
    for (int i = 0; i < n; ++i) {
        const int *src = grid + i * m;
        int *dst = result + i * m;
        int sampled_sum = 0;
        int all_one = 1;

        for (int j = 0; j < m; j += stride) {
            int v = src[j];
            sampled_sum += v;
            if (v != 1) {
                all_one = 0;
            }
        }

        onesRows[i] = all_one;
        if (all_one) {
            fully_one_rows++;
        }

        for (int j = 0; j < m; ++j) {
            int v = src[j];
            if (all_one) {
                dst[j] = v + sampled_sum;
            } else if ((j % stride) == 0) {
                dst[j] = v - sampled_sum;
            } else if (v > sampled_sum) {
                dst[j] = v - sampled_sum;
            } else {
                dst[j] = sampled_sum - v;
            }
        }
    }

    return fully_one_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_grid_stride(const int *grid, int n, int m, int stride, int *result, int *onesRows)
{
    if (grid == 0 || result == 0 || onesRows == 0 || n <= 0 || m <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int fully_one_rows = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);

    for (int i = 0; i < n; ++i) {
        const int32_t *src = (const int32_t *)(grid + (ptrdiff_t)i * m);
        int32_t *dst = (int32_t *)(result + (ptrdiff_t)i * m);

        const int sample_count = (m + stride - 1) / stride;
        vint32m1_t vsum_acc = vzero;
        int all_one = 1;

        for (int s = 0; s < sample_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(sample_count - s));
            vint32m1_t vs = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)s * stride, byte_stride, vl);
            vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, vs, vl);

            if (all_one) {
                vbool32_t m_ne1 = __riscv_vmsne_vx_i32m1_b32(vs, 1, vl);
                if (__riscv_vcpop_m_b32(m_ne1, vl) != 0) {
                    all_one = 0;
                }
            }

            s += (int)vl;
        }

        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum_acc, vinit, vlmax);
        const int sampled_sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

        onesRows[i] = all_one;
        if (all_one) {
            fully_one_rows++;
        }
        if (all_one) {
            for (int j = 0; j < m; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
                vint32m1_t vv = __riscv_vle32_v_i32m1(src + j, vl);
                vint32m1_t out = __riscv_vadd_vx_i32m1(vv, sampled_sum, vl);
                __riscv_vse32_v_i32m1(dst + j, out, vl);
                j += (int)vl;
            }
        } else {
            for (int j = 0; j < m; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
                vint32m1_t vv = __riscv_vle32_v_i32m1(src + j, vl);
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vv, sampled_sum, vl);
                vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), vl);
                __riscv_vse32_v_i32m1(dst + j, vabs, vl);
                j += (int)vl;
            }

            for (int s = 0; s < sample_count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(sample_count - s));
                vint32m1_t vv = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)s * stride, byte_stride, vl);
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vv, sampled_sum, vl);
                __riscv_vsse32_v_i32m1(dst + (ptrdiff_t)s * stride, byte_stride, vdiff, vl);
                s += (int)vl;
            }
        }
    }

    return fully_one_rows;
}
