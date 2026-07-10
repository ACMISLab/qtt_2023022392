/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5446
 * Dataset record id: teacher::codenet_d8ab9a6f47531f42_simple_seed::grounded_direct_v1
 * sample_id: codenet_d8ab9a6f47531f42_simple_seed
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
int card_score_diff(const int *restrict tc, int n, const int *restrict hc, int m) {
    int ts = 0, hs = 0, df;
    for (int i = 0; i < n; ++i) ts += tc[i];
    for (int i = 0; i < m; ++i) hs += hc[i];
    df = ts - hs;
    return df;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int card_score_diff(const int *restrict tc, int n, const int *restrict hc, int m)
{
    int32_t ts = 0;
    int32_t hs = 0;

    if (n > 0) {
        const int32_t *p = (const int32_t *)tc;
        const size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;

        for (; i + (int)vlmax <= n; i += (int)vlmax) {
            const size_t vl = vlmax;
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        ts = __riscv_vmv_x_s_i32m1_i32(vsum);

        for (; i < n; ++i) {
            ts += p[i];
        }
    }

    if (m > 0) {
        const int32_t *p = (const int32_t *)hc;
        const size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;

        for (; i + (int)vlmax <= m; i += (int)vlmax) {
            const size_t vl = vlmax;
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        hs = __riscv_vmv_x_s_i32m1_i32(vsum);

        for (; i < m; ++i) {
            hs += p[i];
        }
    }

    return (int)(ts - hs);
}
