/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5081
 * Dataset record id: teacher::codenet_c76b216eebc7db74_variant_a::grounded_direct_v1
 * sample_id: codenet_c76b216eebc7db74_variant_a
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
int stride_conditional_balance(const int *arr, int n, int stride, int cutoff, int *scratch)
{
    if (arr == 0 || scratch == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int low = arr[0];
    int high = arr[0];
    for (int i = 1; i < n; ++i) {
        int v = arr[i];
        if (v < low) {
            low = v;
        } else if (v > high) {
            high = v;
        }
    }

    int span = high - low + 1;
    int balance = 0;

    for (int i = 0; i < n; ++i) {
        int v = arr[i];
        if ((i % stride) == 0) {
            int normalized = v - low;
            if (normalized >= cutoff) {
                scratch[i] = normalized;
                balance += normalized;
            } else {
                scratch[i] = 0;
            }
        } else {
            int distance_to_high = high - v;
            if (distance_to_high > span / 2) {
                scratch[i] = distance_to_high;
                balance -= distance_to_high;
            } else {
                scratch[i] = 0;
            }
        }
    }

    return balance;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_balance(const int *arr, int n, int stride, int cutoff, int *scratch)
{
    if (arr == 0 || scratch == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int low = arr[0];
    int high = arr[0];
    for (int i = 1; i < n; ++i) {
        int v = arr[i];
        if (v < low) {
            low = v;
        } else if (v > high) {
            high = v;
        }
    }

    int span = high - low + 1;
    int half_span = span / 2;
    int balance = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    int red_buf[1];

    for (int r = 0; r < stride && r < n; ++r) {
        int count = ((n - 1 - r) / stride) + 1;
        vint32m1_t vacc = vzero_max;

        for (int k = 0; k < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            ptrdiff_t base_index = (ptrdiff_t)r + (ptrdiff_t)k * (ptrdiff_t)stride;
            const int *src = arr + base_index;
            int *dst = scratch + base_index;

            vint32m1_t vs = __riscv_vlse32_v_i32m1(src, byte_stride, vl);
            vint32m1_t out;

            if (r == 0) {
                vint32m1_t normalized = __riscv_vsub_vx_i32m1(vs, low, vl);
                vbool32_t keep = __riscv_vmsge_vx_i32m1_b32(normalized, cutoff, vl);
                vbool32_t mzero = __riscv_vmnot_m_b32(keep, vl);
                out = __riscv_vmerge_vxm_i32m1(normalized, 0, mzero, vl);
            } else {
                vint32m1_t vhigh = __riscv_vmv_v_x_i32m1(high, vl);
                vint32m1_t dist = __riscv_vsub_vv_i32m1(vhigh, vs, vl);
                vbool32_t keep = __riscv_vmsgt_vx_i32m1_b32(dist, half_span, vl);
                vbool32_t mzero = __riscv_vmnot_m_b32(keep, vl);
                out = __riscv_vmerge_vxm_i32m1(dist, 0, mzero, vl);
            }

            __riscv_vsse32_v_i32m1(dst, byte_stride, out, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, out, vl);
            k += (int)vl;
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
        __riscv_vse32_v_i32m1(red_buf, red, 1);
        if (r == 0) {
            balance += red_buf[0];
        } else {
            balance -= red_buf[0];
        }
    }

    return balance;
}
