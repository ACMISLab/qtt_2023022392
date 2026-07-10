/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2685
 * Dataset record id: teacher::codenet_62ccb7734bf50b8b_variant_a::grounded_direct_v1
 * sample_id: codenet_62ccb7734bf50b8b_variant_a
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
int strided_conditional_reduce(const int *d, int dd, const int *x, int n, int bb, int *out)
{
    if (!d || !x || !out || dd <= 1 || n <= 0 || bb <= 0) {
        return 0;
    }

    unsigned long long t_lo = 0;
    unsigned long long t_hi = 0;
    long long total = 0;

    for (int i = 0; i < dd - 1; ++i) {
        unsigned long long inc = (unsigned long long)(bb + (i & 3) + 1);
        unsigned long long prev = t_lo;
        t_lo += inc;
        if (t_lo < prev) {
            ++t_hi;
        }

        int stride = 1 + (int)(t_lo % (unsigned long long)bb);
        int start = (int)((t_hi + (unsigned long long)(i * 3 + 1)) % (unsigned long long)stride);
        if (start >= n) {
            start %= n;
        }

        long long local = 0;
        const int *p = x + start;
        for (int j = start; j < n; j += stride, p += stride) {
            int v = *p;
            if (((j / stride) & 1) == 0) {
                local += (long long)(v + d[i]) * (i + 1);
            } else if (v > d[i]) {
                local += v - d[i];
            } else {
                local -= d[i] - v;
            }
        }

        if (i > 0 && local < out[i - 1]) {
            local += out[i - 1] / 2;
        }

        out[i] = (int)local;
        total += local;
    }

    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_reduce(const int *d, int dd, const int *x, int n, int bb, int *out)
{
    if (!d || !x || !out || dd <= 1 || n <= 0 || bb <= 0) {
        return 0;
    }

    unsigned long long t_lo = 0;
    unsigned long long t_hi = 0;
    long long total = 0;

    for (int i = 0; i < dd - 1; ++i) {
        unsigned long long inc = (unsigned long long)(bb + (i & 3) + 1);
        unsigned long long prev = t_lo;
        t_lo += inc;
        if (t_lo < prev) {
            ++t_hi;
        }

        int stride = 1 + (int)(t_lo % (unsigned long long)bb);
        int start = (int)((t_hi + (unsigned long long)(i * 3 + 1)) % (unsigned long long)stride);
        if (start >= n) {
            start %= n;
        }

        int di = d[i];
        int mul = i + 1;
        int terms = (n - 1 - start) / stride + 1;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)terms);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        const int *p = x + start;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        int k = 0;
        while (k < terms) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(terms - k));
            vint32m1_t vx =
                __riscv_vlse32_v_i32m1((const int32_t *)(const void *)p, byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
            vid = __riscv_vand_vx_u32m1(vid, 1u, vl);
            vbool32_t even_mask = __riscv_vmseq_vx_u32m1_b32(vid, 0u, vl);

            vint64m2_t v_even = __riscv_vwadd_vx_i64m2(vx, di, vl);
            v_even = __riscv_vmul_vx_i64m2(v_even, (long long)mul, vl);
            vint64m2_t v_odd = __riscv_vwsub_vx_i64m2(vx, di, vl);

            vint64m2_t vdiff = __riscv_vsub_vv_i64m2(v_even, v_odd, vl);
            vint64m2_t vcontrib = v_odd;
            vcontrib = __riscv_vadd_vv_i64m2_m(even_mask, vcontrib, vdiff, vl);

            vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, vcontrib, vl);

            p += (ptrdiff_t)stride * (ptrdiff_t)vl;
            k += (int)vl;
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        int64_t local64;
        __riscv_vse64_v_i64m1(&local64, red, 1);
        long long local = (long long)local64;

        if (i > 0 && local < out[i - 1]) {
            local += out[i - 1] / 2;
        }

        out[i] = (int)local;
        total += local;
    }

    return (int)total;
}
