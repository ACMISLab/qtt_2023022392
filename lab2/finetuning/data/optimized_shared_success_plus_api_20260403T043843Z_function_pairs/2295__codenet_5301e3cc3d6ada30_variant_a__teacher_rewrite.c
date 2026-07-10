/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2295
 * Dataset record id: teacher::codenet_5301e3cc3d6ada30_variant_a::grounded_direct_v1
 * sample_id: codenet_5301e3cc3d6ada30_variant_a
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
int filter_stride_candidates(const int *values, int n, int stride, int tolerance, int *is_kept, int *picked_index, long long *picked_sum)
{
    if (n <= 0 || stride <= 0) {
        if (picked_sum) {
            *picked_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        is_kept[i] = 1;
    }

    int count = 0;
    long long total = 0;

    for (int i = 0; i < n; ++i) {
        if (is_kept[i] == 0) {
            continue;
        }

        picked_index[count++] = i;
        total += values[i];

        const int *base_ptr = values + i;
        for (int j = i + stride; j < n; j += stride) {
            const int *cand_ptr = values + j;
            int diff = *cand_ptr - *base_ptr;

            if ((diff <= tolerance && diff >= -tolerance) || *cand_ptr < *base_ptr) {
                is_kept[j] = 0;
            }
        }
    }

    if (picked_sum) {
        *picked_sum = total;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_stride_candidates(const int *values, int n, int stride, int tolerance, int *is_kept, int *picked_index, long long *picked_sum)
{
    if (n <= 0 || stride <= 0) {
        if (picked_sum) {
            *picked_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(is_kept + i, ones, vl);
        i += (int)vl;
    }

    int count = 0;
    long long total = 0;
    long byte_stride = (long)stride * (long)sizeof(int);

    for (int i = 0; i < n; ++i) {
        if (is_kept[i] == 0) {
            continue;
        }

        picked_index[count++] = i;
        total += (long long)values[i];

        int j_start = i + stride;
        if (j_start >= n) {
            continue;
        }

        int remaining = 1 + (n - 1 - j_start) / stride;
        int processed = 0;
        const int base_val = values[i];
        const int neg_tolerance = -tolerance;

        while (processed < remaining) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - processed));

            const int *cand_ptr = values + j_start + processed * stride;
            int *keep_ptr = is_kept + j_start + processed * stride;

            vint32m1_t cand_v = __riscv_vlse32_v_i32m1(cand_ptr, byte_stride, vl);
            vint32m1_t keep_v = __riscv_vlse32_v_i32m1(keep_ptr, byte_stride, vl);

            vint32m1_t diff_v = __riscv_vsub_vx_i32m1(cand_v, base_val, vl);
            vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(diff_v, tolerance, vl);
            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(diff_v, neg_tolerance, vl);
            vbool32_t m_within = __riscv_vmand_mm_b32(m_le, m_ge, vl);
            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(cand_v, base_val, vl);
            vbool32_t m_clear = __riscv_vmor_mm_b32(m_within, m_lt, vl);

            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t out_keep_v = __riscv_vmerge_vvm_i32m1(keep_v, zeros, m_clear, vl);
            __riscv_vsse32_v_i32m1(keep_ptr, byte_stride, out_keep_v, vl);

            processed += (int)vl;
        }
    }

    if (picked_sum) {
        *picked_sum = total;
    }
    return count;
}
