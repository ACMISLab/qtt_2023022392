/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4266
 * Dataset record id: teacher::codenet_a41adf70787204f9_variant_a::grounded_direct_v1
 * sample_id: codenet_a41adf70787204f9_variant_a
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
int selective_strided_digit_reduce(const int *src, int count, int stride, int min_digits, int *dst)
{
    int i = 0;
    int pos = 0;
    int acc = 0;

    if (count <= 0 || stride <= 0) {
        return 0;
    }

    while (i < count) {
        int v = src[pos];
        long long n = (long long)v;
        int digits = 0;

        if (n < 0) {
            n = -n;
        }

        if (n == 0) {
            digits = 1;
        } else {
            while (n != 0) {
                n /= 10;
                ++digits;
            }
        }

        if (digits >= min_digits) {
            dst[i] = v;
            acc += v;
        } else {
            dst[i] = 0;
            acc -= digits;
        }

        pos += stride;
        ++i;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int selective_strided_digit_reduce(const int *src, int count, int stride, int min_digits, int *dst)
{
    if (count <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < count) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const int *base = src + (ptrdiff_t)i * (ptrdiff_t)stride;
        const vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        const vint32m1_t vneg = __riscv_vneg_v_i32m1(vs, vl);
        const vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vs, vneg, mneg, vl);
        const vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(vabs);

        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t m;
        vint32m1_t inc;

        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl);
        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl);
        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl);
        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl);
        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl);
        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl);
        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl);
        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl);
        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl);
        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

        const vbool32_t mkeep = __riscv_vmsge_vx_i32m1_b32(digits, min_digits, vl);

        const vint32m1_t out = __riscv_vmerge_vvm_i32m1(vzero, vs, mkeep, vl);
        __riscv_vse32_v_i32m1(dst + i, out, vl);

        const vint32m1_t neg_digits = __riscv_vneg_v_i32m1(digits, vl);
        const vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(neg_digits, vs, mkeep, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, contrib, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_acc, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
