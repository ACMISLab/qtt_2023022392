/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3420
 * Dataset record id: teacher::codenet_81c3eee7a9b1f3fe_simple_seed::grounded_direct_v1
 * sample_id: codenet_81c3eee7a9b1f3fe_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
double codenet_simple_seed_fp_v1_simple_seed(const int *restrict p, int start, int k, double *restrict out_terms)
{
    double ans = 0.0;
    for (int i = 0; i < k; ++i) {
        int m = p[start + i];
        double mm = (double)(m > 0 ? m : 0);
        double sum = mm * (mm + 1.0) * 0.5;
        double term = sum / (double)m;
        out_terms[i] = term;
        ans += term;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const int *restrict p, int start, int k, double *restrict out_terms)
{
    if (k <= 0) {
        return 0.0;
    }

    const int *base = p + start;
    size_t idx = 0;
    const size_t n = (size_t)k;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vacc = vzero;

    while (idx < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - idx);

        vint32mf2_t vm = __riscv_vle32_v_i32mf2(base + idx, vl);
        vint32mf2_t vmm_i = __riscv_vmax_vx_i32mf2(vm, 0, vl);

        vfloat64m1_t vmm = __riscv_vfwcvt_f_x_v_f64m1(vmm_i, vl);
        vfloat64m1_t vden = __riscv_vfwcvt_f_x_v_f64m1(vm, vl);

        vfloat64m1_t vtmp = __riscv_vfadd_vf_f64m1(vmm, 1.0, vl);
        vfloat64m1_t vsum = __riscv_vfmul_vv_f64m1(vmm, vtmp, vl);
        vsum = __riscv_vfmul_vf_f64m1(vsum, 0.5, vl);
        vfloat64m1_t vterm = __riscv_vfdiv_vv_f64m1(vsum, vden, vl);

        __riscv_vse64_v_f64m1(out_terms + idx, vterm, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vterm, vl);

        idx += vl;
    }

    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
