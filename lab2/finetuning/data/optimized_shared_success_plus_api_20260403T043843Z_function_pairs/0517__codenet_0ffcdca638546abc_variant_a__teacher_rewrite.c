/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0517
 * Dataset record id: teacher::codenet_0ffcdca638546abc_variant_a::grounded_direct_v1
 * sample_id: codenet_0ffcdca638546abc_variant_a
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
long long mark_stride_multiples_and_reduce(const int *arr, int n, int stride, int *state) {
    if (arr == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        state[i] = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (state[i] == 0) {
            continue;
        }

        long long p = (long long)arr[i];
        if (p < 0) {
            p = -p;
        }
        if (p <= 1) {
            continue;
        }

        for (int j = i + stride; j < n; j += stride) {
            long long v = (long long)arr[j];
            if (v < 0) {
                v = -v;
            }
            if (v > p && (v % p) == 0) {
                state[j] = 0;
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        if (state[i] != 0) {
            sum += arr[i];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long mark_stride_multiples_and_reduce(const int *arr, int n, int stride, int *state)
{
    if (arr == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(state + i, ones, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int base = 0; base < n; ++base) {
        if (state[base] == 0) {
            continue;
        }

        long long p = (long long)arr[base];
        if (p < 0) {
            p = -p;
        }
        if (p <= 1) {
            continue;
        }
        if (p > 2147483647LL) {
            continue;
        }
        int p_i32 = (int)p;

        int j = base + stride;
        while (j < n) {
            int remaining = (n - j + stride - 1) / stride;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t v_arr = __riscv_vlse32_v_i32m1(arr + j, byte_stride, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v_arr, 0, vl);
            vint32m1_t v_neg = __riscv_vmul_vx_i32m1(v_arr, -1, vl);
            vint32m1_t v_abs = __riscv_vmerge_vvm_i32m1(v_arr, v_neg, mneg, vl);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v_abs, p_i32, vl);
            vint32m1_t v_rem = __riscv_vrem_vx_i32m1(v_abs, p_i32, vl);
            vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(v_rem, 0, vl);
            vbool32_t m_kill = __riscv_vmand_mm_b32(m_gt, m_rem0, vl);

            vint32m1_t v_state = __riscv_vlse32_v_i32m1(state + j, byte_stride, vl);
            v_state = __riscv_vmerge_vxm_i32m1(v_state, 0, m_kill, vl);
            __riscv_vsse32_v_i32m1(state + j, byte_stride, v_state, vl);

            j += (int)(vl * (size_t)stride);
        }
    }

    long long sum = 0;
    for (int k = 0; k < n; ++k) {
        if (state[k] != 0) {
            sum += (long long)arr[k];
        }
    }

    return sum;
}
