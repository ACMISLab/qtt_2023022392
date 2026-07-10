/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0362
 * Dataset record id: teacher::codenet_04fb929a587db255_variant_a::grounded_direct_v1
 * sample_id: codenet_04fb929a587db255_variant_a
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
long long count_strided_gap_triplets(const int *values, int n, int stride, int gap, long long *prefix_triplets)
{
    long long total = 0;
    if (values == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (prefix_triplets != 0) {
        for (int i = 0; i < n; ++i) {
            prefix_triplets[i] = 0;
        }
    }

    for (int j = 1; j < n - 1; ++j) {
        int left_count = 0;
        int right_count = 0;
        int mid = *(values + j * stride);

        for (int i = 0; i < j; ++i) {
            if (*(values + i * stride) + gap <= mid) {
                ++left_count;
            }
        }

        for (int k = j + 1; k < n; ++k) {
            if (mid + gap <= *(values + k * stride)) {
                ++right_count;
            }
        }

        total += (long long)left_count * (long long)right_count;
        if (prefix_triplets != 0) {
            prefix_triplets[j] = total;
        }
    }

    if (prefix_triplets != 0 && n > 1) {
        prefix_triplets[n - 1] = total;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_gap_triplets(const int *values, int n, int stride, int gap, long long *prefix_triplets)
{
    long long total = 0;
    if (values == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (prefix_triplets != 0) {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(prefix_triplets + i), vzero, vl);
            i += (int)vl;
        }
    }

    for (int j = 1; j < n - 1; ++j) {
        int left_count = 0;
        int right_count = 0;
        int mid = *(values + (ptrdiff_t)j * stride);
        int left_thresh = mid - gap;
        int right_thresh = mid + gap;

        for (int i = 0; i < j;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(j - i));
            const int32_t *base = (const int32_t *)(values + (ptrdiff_t)i * stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t m = __riscv_vmsle_vx_i32m1_b32(v, (int32_t)left_thresh, vl);
            left_count += (int)__riscv_vcpop_m_b32(m, vl);
            i += (int)vl;
        }

        for (int k = j + 1; k < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
            const int32_t *base = (const int32_t *)(values + (ptrdiff_t)k * stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t m = __riscv_vmsge_vx_i32m1_b32(v, (int32_t)right_thresh, vl);
            right_count += (int)__riscv_vcpop_m_b32(m, vl);
            k += (int)vl;
        }

        total += (long long)left_count * (long long)right_count;
        if (prefix_triplets != 0) {
            prefix_triplets[j] = total;
        }
    }

    if (prefix_triplets != 0 && n > 1) {
        prefix_triplets[n - 1] = total;
    }

    return total;
}
