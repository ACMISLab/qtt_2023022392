/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0451
 * Dataset record id: teacher::codenet_0a9a6bdafebb491b_variant_a::grounded_direct_v1
 * sample_id: codenet_0a9a6bdafebb491b_variant_a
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
int count_strided_quad_sums(const int *values, int n, int stride, int target, int *bins, int bin_count)
{
    if (values == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int hit_count = 0;
    int limit = n - 3 * stride;

    for (int i = 0; i <= limit; ++i) {
        int sum = 0;
        for (int k = 0; k < 4; ++k) {
            sum += values[i + k * stride];
        }

        if (sum == target) {
            ++hit_count;
        }

        if (bins != 0 && bin_count > 0) {
            int idx = sum % bin_count;
            if (idx < 0) {
                idx += bin_count;
            }
            if (sum >= target) {
                bins[idx] += 1;
            } else {
                bins[idx] -= 1;
            }
        }
    }

    return hit_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quad_sums(const int *values, int n, int stride, int target, int *bins, int bin_count)
{
    if (values == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int limit = n - 3 * stride;
    if (limit < 0) {
        return 0;
    }

    const int count = limit + 1;
    const int use_bins = (bins != 0 && bin_count > 0);

    int hit_count = 0;

    if (!use_bins) {
        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

            vint32m1_t v0 = __riscv_vle32_v_i32m1(values + i, vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(values + i + stride, vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1(values + i + 2 * stride, vl);
            vint32m1_t v3 = __riscv_vle32_v_i32m1(values + i + 3 * stride, vl);

            vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
            vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(s01, s23, vl);

            vbool32_t match = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
            hit_count += (int)__riscv_vcpop_m_b32(match, vl);

            i += (int)vl;
        }
        return hit_count;
    }

    for (int i = 0; i < count; ++i) {
        int sum = 0;
        sum += values[i];
        sum += values[i + stride];
        sum += values[i + 2 * stride];
        sum += values[i + 3 * stride];

        if (sum == target) {
            ++hit_count;
        }

        int idx = sum % bin_count;
        if (idx < 0) {
            idx += bin_count;
        }
        if (sum >= target) {
            bins[idx] += 1;
        } else {
            bins[idx] -= 1;
        }
    }

    return hit_count;
}
