/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4240
 * Dataset record id: teacher::codenet_a2e6441144ae8797_variant_a::grounded_direct_v1
 * sample_id: codenet_a2e6441144ae8797_variant_a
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
long long stride_factor_parity_reduce(const long long *src, int n, int stride, int *factor_counts) {
    long long acc = 0;
    if (!src || !factor_counts || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        long long v = src[i * stride];
        unsigned long long x = (unsigned long long)(v < 0 ? -(unsigned long long)v : (unsigned long long)v);
        int count = 0;
        unsigned long long d = 2;

        while (x > 1 && d <= x / d) {
            while (x % d == 0) {
                x /= d;
                ++count;
            }
            d = (d == 2) ? 3 : (d + 2);
        }
        if (x > 1) {
            ++count;
        }

        factor_counts[i] = count;
        if (count & 1) {
            acc -= v;
        } else {
            acc += v;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_factor_parity_reduce(const long long *src, int n, int stride, int *factor_counts)
{
    if (!src || !factor_counts || n <= 0 || stride <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    const vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc = vzero;

    ptrdiff_t elem_stride = (ptrdiff_t)stride;

    for (int i = 0; i < n; i += (int)vlmax) {
        const int rem = n - i;
        const int chunk = (rem < (int)vlmax) ? rem : (int)vlmax;
        const vbool64_t m_active = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)chunk, vlmax);

        int64_t vbuf[vlmax];
        uint64_t oddbuf[vlmax];

        const long long *sp = src + (ptrdiff_t)i * elem_stride;
        for (int j = 0; j < chunk; ++j) {
            long long v = sp[(ptrdiff_t)j * elem_stride];
            unsigned long long x =
                (unsigned long long)(v < 0 ? -(unsigned long long)v : (unsigned long long)v);
            int count = 0;
            unsigned long long d = 2;

            while (x > 1 && d <= x / d) {
                while (x % d == 0) {
                    x /= d;
                    ++count;
                }
                d = (d == 2) ? 3 : (d + 2);
            }
            if (x > 1) {
                ++count;
            }

            factor_counts[i + j] = count;
            vbuf[j] = (int64_t)v;
            oddbuf[j] = (uint64_t)(count & 1);
        }

        const vint64m1_t vv = __riscv_vle64_v_i64m1_m(m_active, (const int64_t *)vbuf, vlmax);
        const vuint64m1_t vodd = __riscv_vle64_v_u64m1_m(m_active, (const uint64_t *)oddbuf, vlmax);
        vbool64_t modd = __riscv_vmsne_vx_u64m1_b64(vodd, 0, vlmax);
        modd = __riscv_vmand_mm_b64(m_active, modd, vlmax);

        const vint64m1_t vneg = __riscv_vneg_v_i64m1(vv, vlmax);
        vint64m1_t vsigned = __riscv_vmerge_vvm_i64m1(vv, vneg, modd, vlmax);
        vsigned = __riscv_vmerge_vvm_i64m1(vzero, vsigned, m_active, vlmax);
        vacc = __riscv_vadd_vv_i64m1(vacc, vsigned, vlmax);
    }

    const vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
