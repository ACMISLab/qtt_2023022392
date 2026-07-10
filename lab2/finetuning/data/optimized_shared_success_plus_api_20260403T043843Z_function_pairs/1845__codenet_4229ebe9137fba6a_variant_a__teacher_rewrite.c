/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1845
 * Dataset record id: teacher::codenet_4229ebe9137fba6a_variant_a::grounded_direct_v1
 * sample_id: codenet_4229ebe9137fba6a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int strided_predecessor_reduce(const int *arr, int n, int k, int stride, int *sum_lt_k) {
    int i = 0;
    int pre = 0;
    int found = 0;
    int sum = 0;

    if (sum_lt_k) {
        *sum_lt_k = 0;
    }
    if (arr == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    while (i < n) {
        int v = arr[i];
        if (v < k) {
            sum += v;
            if (!found || v > pre) {
                pre = v;
                found = 1;
            }
        } else if (v > k && i + stride < n) {
            int next = arr[i + stride];
            if (next < k && (!found || next > pre)) {
                pre = next;
                found = 1;
            }
        }
        i += stride;
    }

    if (sum_lt_k) {
        *sum_lt_k = sum;
    }
    return found ? pre : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_predecessor_reduce(const int *arr, int n, int k, int stride, int *sum_lt_k)
{
    if (sum_lt_k) {
        *sum_lt_k = 0;
    }
    if (arr == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    const int count = (n - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vk = __riscv_vmv_v_x_i32m1(k, vlmax);
    const int int_min = (-2147483647 - 1);
    const vint32m1_t vmin = __riscv_vmv_v_x_i32m1(int_min, vlmax);

    vint32m1_t vsum = vzero;
    vint32m1_t vmax = vmin;

    for (int p = 0; p < count; p += (int)vlmax) {
        const unsigned int remaining = (unsigned int)(count - p);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

        const int *base = arr + (long)p * stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vlmax);
        v = __riscv_vmerge_vvm_i32m1(vk, v, m, vlmax);

        const vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(v, k, vlmax);

        const vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, v, lt, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vlmax);

        const vint32m1_t vmax_in = __riscv_vmerge_vvm_i32m1(vmin, v, lt, vlmax);
        vmax = __riscv_vmax_vv_i32m1(vmax, vmax_in, vlmax);
    }

    int lane_buf[vlmax];

    __riscv_vse32_v_i32m1(lane_buf, vsum, vlmax);
    int sum = 0;
    for (size_t i = 0; i < vlmax; ++i) {
        sum += lane_buf[i];
    }

    __riscv_vse32_v_i32m1(lane_buf, vmax, vlmax);
    int pre = int_min;
    for (size_t i = 0; i < vlmax; ++i) {
        int s = lane_buf[i];
        if (s > pre) {
            pre = s;
        }
    }

    if (sum_lt_k) {
        *sum_lt_k = sum;
    }
    return (pre != int_min) ? pre : -1;
}
