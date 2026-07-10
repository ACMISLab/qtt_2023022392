/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5551
 * Dataset record id: teacher::codenet_dd41b8a7ceb83d55_simple_seed::grounded_direct_v1
 * sample_id: codenet_dd41b8a7ceb83d55_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_fp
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
double rvv_seed_pq_total_fp(const float *restrict edg_w, int m, float *restrict qbuf, int *restrict out_ok)
{
    double total = 0.0;
    for (int i = 0; i < m; ++i) {
        qbuf[i] = edg_w[i];
    }
    int ok = 0;
    int idx = 0;
    while (idx < m) {
        total += (double)qbuf[idx];
        idx++;
    }
    if (out_ok) {
        *out_ok = ok;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_pq_total_fp(const float *restrict edg_w, int m, float *restrict qbuf, int *restrict out_ok)
{
    double total = 0.0;
    int ok = 0;

    if (m > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
        vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        int i = 0;
        while (i < m) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));

            vfloat32m1_t v = __riscv_vle32_v_f32m1(edg_w + i, vl);
            __riscv_vse32_v_f32m1(qbuf + i, v, vl);

            vfloat64m2_t vd = __riscv_vfwcvt_f_f_v_f64m2(v, vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, vd, vl);

            i += (int)vl;
        }

        const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        const vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
        total = __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    if (out_ok) {
        *out_ok = ok;
    }
    return total;
}
