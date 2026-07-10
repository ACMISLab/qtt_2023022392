/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6222
 * Dataset record id: teacher::codenet_b3e20c42f0068d89_simple_seed::whitelist_strict_v1
 * sample_id: codenet_b3e20c42f0068d89_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int compute_ma_mi_diff(const int *restrict v, int n) {
    int ma = 0;
    int mi = 0;
    int weight = 1;

    for (int i = 1; i < n; ++i) {
        weight *= 10;
    }

    for (int i = 0; i < n; ++i) {
        ma += v[i] * weight;
        mi += v[n - 1 - i] * weight;
        weight /= 10;
    }

    return ma - mi;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_ma_mi_diff(const int *restrict v, int n)
{
    if (n <= 1) return 0;

    const int32_t *v32 = (const int32_t *)(const void *)v;
    int32_t pow10[n];

    int64_t p = 1;
    for (int i = n - 1; i >= 0; --i) {
        pow10[i] = (int32_t)p;
        p *= 10;
    }

    const ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vf = __riscv_vle32_v_i32m1(v32 + i, vl);
        const int32_t *back_base = v32 + (ptrdiff_t)(n - 1 - i);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(back_base, neg_stride, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vf, vb, vl);

        vint32m1_t vpow = __riscv_vle32_v_i32m1(pow10 + i, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vwmul_vv_i64m2(vdiff, vpow, vl), vl);

        i += (int)vl;
    }

    const vint64m1_t red0 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, red0, vlmax);
    return (int)__riscv_vmv_x_s_i64m1_i64(vred);
}
