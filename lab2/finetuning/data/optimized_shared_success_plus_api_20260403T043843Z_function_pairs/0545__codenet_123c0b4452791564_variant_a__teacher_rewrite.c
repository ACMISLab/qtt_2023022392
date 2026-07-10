/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0545
 * Dataset record id: teacher::codenet_123c0b4452791564_variant_a::grounded_direct_v1
 * sample_id: codenet_123c0b4452791564_variant_a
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
long long build_strided_prefix_product(const int *src, int n, int stride, long long *prefix) {
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long long first = src[0];
    if (first <= 0) {
        first = 1;
    }
    prefix[0] = first;

    for (int i = 1; i < n; ++i) {
        int idx = i * stride;
        long long term = src[idx];
        if (term <= 0) {
            term = 1;
        }
        prefix[i] = prefix[i - 1] * term;
        if ((src[idx] & 1) == 0) {
            prefix[i] += i;
        }
    }

    long long reduced = 0;
    for (int i = 0; i < n; ++i) {
        if ((i % 3) == 0) {
            reduced += prefix[i];
        } else {
            reduced -= prefix[i];
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_strided_prefix_product(const int *src, int n, int stride, long long *prefix)
{
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long long first = (long long)src[0];
    if (first <= 0) {
        first = 1;
    }
    prefix[0] = first;

    for (int i = 1; i < n; ++i) {
        int idx = i * stride;
        int raw = src[idx];
        long long term = (long long)raw;
        if (term <= 0) {
            term = 1;
        }
        long long v = prefix[i - 1] * term;
        if ((raw & 1) == 0) {
            v += (long long)i;
        }
        prefix[i] = v;
    }

    ptrdiff_t pstride = (ptrdiff_t)(3 * sizeof(long long));

    int c0 = (n + 2) / 3;
    int c1 = (n + 1) / 3;
    int c2 = n / 3;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vint64m1_t vacc0 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc1 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc2 = __riscv_vmv_v_x_i64m1(0, vlmax);

    const long long *p0 = prefix;
    while (c0 > 0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)c0);
        vint64m1_t v = __riscv_vlse64_v_i64m1((const int64_t *)p0, pstride, vl);
        vacc0 = __riscv_vadd_vv_i64m1(vacc0, v, vl);
        p0 += (ptrdiff_t)vl * 3;
        c0 -= (int)vl;
    }

    const long long *p1 = prefix + 1;
    while (c1 > 0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)c1);
        vint64m1_t v = __riscv_vlse64_v_i64m1((const int64_t *)p1, pstride, vl);
        vacc1 = __riscv_vadd_vv_i64m1(vacc1, v, vl);
        p1 += (ptrdiff_t)vl * 3;
        c1 -= (int)vl;
    }

    const long long *p2 = prefix + 2;
    while (c2 > 0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)c2);
        vint64m1_t v = __riscv_vlse64_v_i64m1((const int64_t *)p2, pstride, vl);
        vacc2 = __riscv_vadd_vv_i64m1(vacc2, v, vl);
        p2 += (ptrdiff_t)vl * 3;
        c2 -= (int)vl;
    }

    vint64m1_t r0 = __riscv_vredsum_vs_i64m1_i64m1(vacc0, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    vint64m1_t r1 = __riscv_vredsum_vs_i64m1_i64m1(vacc1, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    vint64m1_t r2 = __riscv_vredsum_vs_i64m1_i64m1(vacc2, __riscv_vmv_v_x_i64m1(0, 1), vlmax);

    int64_t sum0 = 0;
    int64_t sum1 = 0;
    int64_t sum2 = 0;
    __riscv_vse64_v_i64m1(&sum0, r0, 1);
    __riscv_vse64_v_i64m1(&sum1, r1, 1);
    __riscv_vse64_v_i64m1(&sum2, r2, 1);

    return (long long)sum0 - (long long)sum1 - (long long)sum2;
}
