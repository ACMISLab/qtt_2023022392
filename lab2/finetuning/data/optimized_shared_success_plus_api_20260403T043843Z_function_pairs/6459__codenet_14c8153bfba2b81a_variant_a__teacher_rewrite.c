/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6459
 * Dataset record id: teacher::codenet_14c8153bfba2b81a_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_14c8153bfba2b81a_variant_a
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
int forward_strided_reduce(const int *data, int n, int index, int stride, int threshold, int *partial_sum) {
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (index < -1) {
        index = -1;
    }

    int acc = 0;
    int out_pos = 0;

    for (int i = index + 1; i < n; i += stride) {
        int v = *(data + i);
        if (v >= threshold) {
            acc += v;
        } else {
            acc -= (threshold - v);
        }

        if (partial_sum != 0) {
            partial_sum[out_pos] = acc;
        }
        out_pos++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int forward_strided_reduce(const int *data, int n, int index, int stride, int threshold, int *partial_sum)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (index < -1) {
        index = -1;
    }

    int start = index + 1;
    if (start >= n) {
        return 0;
    }

    int count = ((n - 1 - start) / stride) + 1;
    int acc = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *base = data + start + k * stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v, threshold, vl);
        vint32m1_t delta = __riscv_vsub_vx_i32m1_m(mlt, v, threshold, vl);

        vint32m1_t scan = delta;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t sh = __riscv_vslideup_vx_i32m1(vzero, scan, off, vl);
            scan = __riscv_vadd_vv_i32m1(scan, sh, vl);
        }

        scan = __riscv_vadd_vx_i32m1(scan, acc, vl);
        if (partial_sum != 0) {
            __riscv_vse32_v_i32m1(partial_sum + k, scan, vl);
        }

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(scan, (size_t)(vl - 1), vl);
        acc = __riscv_vmv_x_s_i32m1_i32(vlast);

        k += (int)vl;
    }

    return acc;
}
