/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6532
 * Dataset record id: teacher::codenet_1d4f9b3421c0fe44_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1d4f9b3421c0fe44_variant_a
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
long long sieve_inspired_stride_score(const int *values, int n, int stride, int *flags) {
    if (values == 0 || flags == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        flags[i] = 0;
    }

    for (int i = 2; i < n; ++i) {
        if (flags[i] != 0 || values[i] <= 0) {
            continue;
        }

        int step = i * stride;
        if (step <= 0) {
            step = i;
        }

        for (int j = i + step; j < n; j += step) {
            if (values[j] >= values[i]) {
                flags[j] = 1;
            } else {
                flags[j] = 2;
            }
        }
    }

    long long total = 0;
    for (int i = 0; i < n; i += stride) {
        if (flags[i] == 0) {
            total += (long long)values[i];
        } else if (flags[i] == 1) {
            total -= (long long)(values[i] / 2);
        } else {
            total += (long long)(values[i] % 3);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sieve_inspired_stride_score(const int *values, int n, int stride, int *flags)
{
    if (values == 0 || flags == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        int i = 0;
        for (; i + (int)vl <= n; i += (int)vl) {
            __riscv_vse32_v_i32m1((int32_t *)(flags + i), vzero, vl);
        }
        for (; i < n; ++i) {
            flags[i] = 0;
        }
    }

    for (int i = 2; i < n; ++i) {
        if (flags[i] != 0 || values[i] <= 0) {
            continue;
        }

        int step = i * stride;
        if (step <= 0) {
            step = i;
        }

        for (int j = i + step; j < n; j += step) {
            if (values[j] >= values[i]) {
                flags[j] = 1;
            } else {
                flags[j] = 2;
            }
        }
    }

    long long total = 0;

    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl = __riscv_vsetvl_e32m1((size_t)count);

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

    const int *vp = values;
    const int *fp = flags;
    int t = 0;
    for (; t + (int)vl <= count; t += (int)vl) {
        const vint32m1_t v_vals = __riscv_vlse32_v_i32m1((const int32_t *)vp, byte_stride, vl);
        const vint32m1_t v_flg = __riscv_vlse32_v_i32m1((const int32_t *)fp, byte_stride, vl);

        const vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(v_flg, 0, vl);
        const vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(v_flg, 1, vl);

        const vint32m1_t v_div2 = __riscv_vdiv_vx_i32m1(v_vals, 2, vl);
        const vint32m1_t v_negdiv2 = __riscv_vneg_v_i32m1(v_div2, vl);
        const vint32m1_t v_rem3 = __riscv_vrem_vx_i32m1(v_vals, 3, vl);

        vint32m1_t v_contrib = v_rem3;
        v_contrib = __riscv_vmerge_vvm_i32m1(v_contrib, v_negdiv2, m1, vl);
        v_contrib = __riscv_vmerge_vvm_i32m1(v_contrib, v_vals, m0, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(v_contrib, vl), vl);

        vp += (ptrdiff_t)vl * (ptrdiff_t)stride;
        fp += (ptrdiff_t)vl * (ptrdiff_t)stride;
    }

    total += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vl));

    for (; t < count; ++t, vp += stride, fp += stride) {
        int fl = *fp;
        int v = *vp;
        if (fl == 0) {
            total += (long long)v;
        } else if (fl == 1) {
            total -= (long long)(v / 2);
        } else {
            total += (long long)(v % 3);
        }
    }

    return total;
}
