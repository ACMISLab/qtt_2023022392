/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3373
 * Dataset record id: teacher::codenet_8079ac25c7d51833_variant_a::grounded_direct_v1
 * sample_id: codenet_8079ac25c7d51833_variant_a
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
int sieve_style_stride_reduce(const int *arr, int n, int limit, int stride, int *mask, long long *sum_out) {
    if (!arr || !mask || !sum_out || n <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = (arr[i] >= 0) ? 1 : 0;
    }

    if (limit > n - 1) {
        limit = n - 1;
    }
    if (limit < 2) {
        limit = 1;
    }

    for (int i = 2; i <= limit; ++i) {
        if (mask[i]) {
            long long start = 1LL * i * i;
            if (start >= n) {
                continue;
            }
            for (int j = (int)start; j < n; j += i) {
                int ref_idx = j - stride;
                int ref_val = (ref_idx >= 0) ? arr[ref_idx] : arr[0];
                if (arr[j] <= ref_val) {
                    mask[j] = 0;
                }
            }
        }
    }

    long long acc = 0;
    int kept = 0;
    for (int k = 0; k < n; k += stride) {
        if (mask[k]) {
            acc += (long long)arr[k];
            ++kept;
        }
    }

    *sum_out = acc;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_style_stride_reduce(const int *arr, int n, int limit, int stride, int *mask, long long *sum_out)
{
    if (!arr || !mask || !sum_out || n <= 0 || stride <= 0) {
        return -1;
    }

    const int ref_val0 = arr[0];
    const int scalar_j_limit = stride < n ? stride : n;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v_arr = __riscv_vle32_v_i32m1(arr + i, vl);
        vbool32_t m_nonneg = __riscv_vmsge_vx_i32m1_b32(v_arr, 0, vl);
        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_mask = __riscv_vmerge_vxm_i32m1(v_zero, 1, m_nonneg, vl);
        __riscv_vse32_v_i32m1(mask + i, v_mask, vl);
        i += (int)vl;
    }

    if (limit > n - 1) {
        limit = n - 1;
    }
    if (limit < 2) {
        limit = 1;
    }

    for (int i = 2; i <= limit; ++i) {
        if (mask[i]) {
            long long start = 1LL * i * i;
            if (start >= n) {
                continue;
            }

            int j = (int)start;
            for (; j < scalar_j_limit; j += i) {
                if (arr[j] <= ref_val0) {
                    mask[j] = 0;
                }
            }

            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            for (; j < n; ) {
                int remaining = 1 + (n - 1 - j) / i;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t v_cur = __riscv_vlse32_v_i32m1(arr + j, byte_stride, vl);
                vint32m1_t v_ref = __riscv_vlse32_v_i32m1(arr + (j - stride), byte_stride, vl);
                vbool32_t m_clear = __riscv_vmsle_vv_i32m1_b32(v_cur, v_ref, vl);

                vint32m1_t v_old_mask = __riscv_vlse32_v_i32m1(mask + j, byte_stride, vl);
                vint32m1_t v_new_mask = __riscv_vmerge_vxm_i32m1(v_old_mask, 0, m_clear, vl);
                __riscv_vsse32_v_i32m1(mask + j, byte_stride, v_new_mask, vl);

                j += (int)(vl * (size_t)i);
            }
        }
    }

    long long acc = 0;
    int kept = 0;
    for (int k = 0; k < n; k += stride) {
        if (mask[k]) {
            acc += (long long)arr[k];
            ++kept;
        }
    }

    *sum_out = acc;
    return kept;
}
