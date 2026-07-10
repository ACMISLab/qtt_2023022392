/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5920
 * Dataset record id: teacher::codenet_fc43491236026e96_variant_a::grounded_direct_v1
 * sample_id: codenet_fc43491236026e96_variant_a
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
long long sum_values_with_min_digits_stride(const int *data, int n, int stride, int min_digits) {
    if (!data || n <= 0 || stride <= 0 || min_digits <= 0) return 0;

    long long sum = 0;
    int i = 0;
    while (i < n) {
        int v = data[i * stride];
        unsigned int x = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
        int digits = 1;

        while (x /= 10u) {
            digits++;
        }

        if (digits >= min_digits) {
            sum += (long long)v;
        }
        i++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sum_values_with_min_digits_stride(const int *data, int n, int stride, int min_digits)
{
    if (!data || n <= 0 || stride <= 0 || min_digits <= 0) return 0;

    if (min_digits <= 1) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        vint64m2_t acc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        int step = (int)vlmax;
        for (; i + step <= n; i += step) {
            const int32_t *base = (const int32_t *)(data + (size_t)i * (size_t)stride);
            vint32m1_t v32 = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vlmax);
            acc = __riscv_vadd_vv_i64m2(acc, v64, vlmax);
        }

        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(acc, z, vlmax);
        int64_t tmp[1];
        __riscv_vse64_v_i64m1(tmp, red, 1);
        long long sum = (long long)tmp[0];

        for (; i < n; ++i) {
            sum += (long long)data[(size_t)i * (size_t)stride];
        }
        return sum;
    }

    if (min_digits > 10) return 0;

    unsigned int threshold = 1u;
    for (int d = 1; d < min_digits; ++d) threshold *= 10u;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    vint64m2_t acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    int step = (int)vlmax;
    for (; i + step <= n; i += step) {
        const int32_t *base = (const int32_t *)(data + (size_t)i * (size_t)stride);
        vint32m1_t v32 = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vlmax);

        vint64m2_t sign = __riscv_vsra_vx_i64m2(v64, 63, vlmax);
        vint64m2_t abs = __riscv_vxor_vv_i64m2(v64, sign, vlmax);
        abs = __riscv_vsub_vv_i64m2(abs, sign, vlmax);

        vbool32_t m = __riscv_vmsge_vx_i64m2_b32(abs, (int64_t)threshold, vlmax);
        acc = __riscv_vadd_vv_i64m2_m(m, acc, v64, vlmax);
    }

    vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(acc, z, vlmax);
    int64_t tmp[1];
    __riscv_vse64_v_i64m1(tmp, red, 1);
    long long sum = (long long)tmp[0];

    for (; i < n; ++i) {
        int v = data[(size_t)i * (size_t)stride];
        unsigned int x = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
        if (x >= threshold) sum += (long long)v;
    }

    return sum;
}
