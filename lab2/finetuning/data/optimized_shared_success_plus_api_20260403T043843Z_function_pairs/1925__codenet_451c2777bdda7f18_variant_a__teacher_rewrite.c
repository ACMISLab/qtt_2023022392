/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1925
 * Dataset record id: teacher::codenet_451c2777bdda7f18_variant_a::grounded_direct_v1
 * sample_id: codenet_451c2777bdda7f18_variant_a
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
int adaptive_stride_reduce(const int *x, int n, unsigned int pattern, int threshold) {
    int acc = 0;
    int stride = 1;

    if (x == 0 || n <= 0) {
        return 0;
    }

    while (pattern != 0U && stride <= n) {
        int i = stride - 1;
        while (i < n) {
            int v = *(x + i);
            if (pattern & 1U) {
                if (v >= threshold) {
                    acc += v * stride;
                } else {
                    acc += threshold - v;
                }
            } else {
                if (v <= -threshold) {
                    acc -= v;
                } else {
                    acc -= stride;
                }
            }
            i += stride;
        }

        pattern >>= 1;
        if (stride > n / 2) {
            break;
        }
        stride *= 2;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int adaptive_stride_reduce(const int *x, int n, unsigned int pattern, int threshold)
{
    int acc = 0;
    int stride = 1;

    if (x == 0 || n <= 0) {
        return 0;
    }

    while (pattern != 0U && stride <= n) {
        int start = stride - 1;
        int count = n / stride;

        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        int remaining = count;
        const int32_t *base = (const int32_t *)(x + (ptrdiff_t)start);

        if ((pattern & 1U) != 0U) {
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vx, (int32_t)threshold, vl);
                vint32m1_t vmul = __riscv_vmul_vx_i32m1(vx, (int32_t)stride, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vl);
                vint32m1_t vthr_minus_v = __riscv_vadd_vx_i32m1(vneg, (int32_t)threshold, vl);
                vint32m1_t vterm = __riscv_vmerge_vvm_i32m1(vthr_minus_v, vmul, mge, vl);

                vacc = __riscv_vadd_vv_i32m1(vacc, vterm, vl);
                base += (ptrdiff_t)stride * (ptrdiff_t)vl;
                remaining -= (int)vl;
            }
        } else {
            int neg_threshold = -threshold;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                vbool32_t mle = __riscv_vmsle_vx_i32m1_b32(vx, (int32_t)neg_threshold, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vl);
                vint32m1_t vneg_stride = __riscv_vmv_v_x_i32m1(-stride, vl);
                vint32m1_t vterm = __riscv_vmerge_vvm_i32m1(vneg_stride, vneg, mle, vl);

                vacc = __riscv_vadd_vv_i32m1(vacc, vterm, vl);
                base += (ptrdiff_t)stride * (ptrdiff_t)vl;
                remaining -= (int)vl;
            }
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vsum, 1);
        acc += (int)tmp;

        pattern >>= 1;
        if (stride > n / 2) {
            break;
        }
        stride *= 2;
    }

    return acc;
}
