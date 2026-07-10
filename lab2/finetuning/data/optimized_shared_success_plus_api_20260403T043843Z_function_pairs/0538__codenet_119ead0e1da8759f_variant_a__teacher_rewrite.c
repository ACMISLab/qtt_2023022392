/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0538
 * Dataset record id: teacher::codenet_119ead0e1da8759f_variant_a::grounded_direct_v1
 * sample_id: codenet_119ead0e1da8759f_variant_a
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
long long build_strided_inverse_reduce(const int *input, int *output, int n, int stride, int x, int y, int threshold) {
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || x == 0) {
        return 0;
    }

    int itr = 0;
    long long aux = 0;
    int ax = x > 0 ? x : -x;
    int limit = ax * 4 + 8;
    if (limit < 16) {
        limit = 16;
    }

    do {
        aux = (long long)y * itr + 1;
        itr++;
        if (itr > limit) {
            return 0;
        }
    } while (aux % x != 0);

    int scale = (int)(aux / x);

    long long sum = 0;
    int i = 0;
    while (i < n) {
        int idx = i * stride;
        long long v = (long long)input[idx] * scale;

        if (v >= threshold) {
            v -= threshold;
        } else if (v <= -threshold) {
            v += threshold;
        } else {
            v = -v;
        }

        output[idx] = (int)v;
        sum += output[idx];
        i++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_strided_inverse_reduce(const int *input, int *output, int n, int stride, int x, int y, int threshold)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || x == 0) {
        return 0;
    }

    int itr = 0;
    long long aux = 0;
    int ax = x > 0 ? x : -x;
    int limit = ax * 4 + 8;
    if (limit < 16) {
        limit = 16;
    }

    do {
        aux = (long long)y * itr + 1;
        itr++;
        if (itr > limit) {
            return 0;
        }
    } while (aux % x != 0);

    int scale = (int)(aux / x);
    long long sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    long long thr = (long long)threshold;
    long long negthr = -thr;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int *in_ptr = input + (ptrdiff_t)i * (ptrdiff_t)stride;
        int *out_ptr = output + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t vin = __riscv_vlse32_v_i32m1(in_ptr, byte_stride, vl);
        vint64m2_t vprod = __riscv_vwmul_vx_i64m2(vin, scale, vl);

        vbool32_t mge = __riscv_vmsge_vx_i64m2_b32(vprod, thr, vl);
        vbool32_t mlt = __riscv_vmslt_vx_i64m2_b32(vprod, thr, vl);
        vbool32_t mle = __riscv_vmsle_vx_i64m2_b32(vprod, negthr, vl);
        vbool32_t melse = __riscv_vmand_mm_b32(mlt, mle, vl);

        vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t vres = __riscv_vsub_vv_i64m2(vzero, vprod, vl);
        vint64m2_t vge = __riscv_vsub_vx_i64m2(vprod, thr, vl);
        vint64m2_t vle = __riscv_vadd_vx_i64m2(vprod, thr, vl);

        vres = __riscv_vmerge_vvm_i64m2(vres, vge, mge, vl);
        vres = __riscv_vmerge_vvm_i64m2(vres, vle, melse, vl);

        vint32m1_t vout = __riscv_vnsra_wx_i32m1(vres, 0, vl);
        __riscv_vsse32_v_i32m1(out_ptr, byte_stride, vout, vl);

        vint64m2_t vout64 = __riscv_vwmul_vx_i64m2(vout, 1, vl);
        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vsumv = __riscv_vredsum_vs_i64m2_i64m1(vout64, vzero1, vl);
        sum += __riscv_vmv_x_s_i64m1_i64(vsumv);

        i += (int)vl;
    }

    return sum;
}
