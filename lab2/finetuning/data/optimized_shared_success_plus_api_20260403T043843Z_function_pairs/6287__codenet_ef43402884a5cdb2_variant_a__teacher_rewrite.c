/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6287
 * Dataset record id: teacher::codenet_ef43402884a5cdb2_variant_a::whitelist_strict_v1
 * sample_id: codenet_ef43402884a5cdb2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long reduce_strided_digit_score(const int *src, int n, int stride, int gate, int *marks) {
    long long acc = 0;
    int i = 0;
    if (stride < 1) {
        stride = 1;
    }
    while (i < n) {
        int v = *(src + i);
        unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
        int digit_sum = 0;
        while (u > 0U) {
            digit_sum += (int)(u % 10U);
            u /= 10U;
        }
        if (digit_sum >= gate) {
            acc += digit_sum;
            *(marks + i) = 1;
        } else {
            acc -= digit_sum;
            *(marks + i) = 0;
        }
        i += stride;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

long long reduce_strided_digit_score(const int *src, int n, int stride, int gate, int *marks)
{
    if (stride < 1) {
        stride = 1;
    }
    if (n <= 0) {
        return 0;
    }

    const size_t ustride = (size_t)stride;
    const size_t total_iters = ((size_t)n + ustride - 1u) / ustride;
    size_t vl = __riscv_vsetvl_e32m1(total_iters);

    const ptrdiff_t bstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vec_iters = total_iters / vl;
    size_t rem_iters = total_iters - vec_iters * vl;

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

    for (size_t t = 0; t < vec_iters; ++t) {
        int idx = (int)(t * vl * ustride);

        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(src + idx), bstride, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);

        vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(v);
        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vuneg = __riscv_vsub_vv_u32m1(vzero_u, vu, vl);
        vu = __riscv_vmerge_vvm_u32m1(vu, vuneg, mneg, vl);

        vuint32m1_t vds = __riscv_vmv_v_x_u32m1(0, vl);
        for (int it = 0; it < 10; ++it) {
            vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vu, 10u, vl);
            vds = __riscv_vadd_vv_u32m1(vds, vrem, vl);
            vu = __riscv_vdivu_vx_u32m1(vu, 10u, vl);
        }

        vint32m1_t vds_i = __riscv_vreinterpret_v_u32m1_i32m1(vds);
        vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vds_i, gate, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vmark = __riscv_vmerge_vvm_i32m1(vzero_i, vone, mge, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(marks + idx), bstride, vmark, vl);

        vint32m1_t vnegds = __riscv_vneg_v_i32m1(vds_i, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vnegds, vds_i, mge, vl);
        vint64m2_t vcontrib64 = __riscv_vwcvt_x_x_v_i64m2(vcontrib, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);
    }

    long long tail_acc = 0;
    if (rem_iters) {
        int idx = (int)(vec_iters * vl * ustride);
        for (size_t k = 0; k < rem_iters; ++k) {
            int pos = idx + (int)(k * ustride);
            int v = src[pos];

            unsigned int u = (v < 0) ? (unsigned int)(0u - (unsigned int)v) : (unsigned int)v;
            int digit_sum = 0;
            while (u > 0U) {
                digit_sum += (int)(u % 10U);
                u /= 10U;
            }

            if (digit_sum >= gate) {
                marks[pos] = 1;
                tail_acc += (long long)digit_sum;
            } else {
                marks[pos] = 0;
                tail_acc -= (long long)digit_sum;
            }
        }
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl);
    long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    return acc + tail_acc;
}
