/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0999
 * Dataset record id: teacher::codenet_22d6698c7c0c4da6_simple_seed::grounded_direct_v1
 * sample_id: codenet_22d6698c7c0c4da6_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(int n, int m, const double *restrict prob)
{
    if (n < 0) return 1.0;
    if (m < 0) {
        double x = 1.0;
        int len = n + 1;
        for (int i = 0; i < len; ++i) x *= (1.0 - prob[i]);
        return x;
    }
    return 1.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(int n, int m, const double *restrict prob)
{
    if (n < 0) return 1.0;

    if (m < 0) {
        int len = n + 1;
        size_t len_sz = (size_t)len;
        size_t vlmax = __riscv_vsetvl_e64m1(len_sz);

        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(1.0, vlmax);
        size_t i = 0;
        while (i < len_sz) {
            size_t vl = __riscv_vsetvl_e64m1(len_sz - i);
            vfloat64m1_t vprob = __riscv_vle64_v_f64m1(prob + i, vl);
            vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
            vfloat64m1_t vfac = __riscv_vfsub_vv_f64m1(vone, vprob, vl);
            vacc = __riscv_vfmul_vv_f64m1_tu(vacc, vacc, vfac, vl);
            i += vl;
        }

        double x = 1.0;
        vfloat64m1_t vtmp = vacc;
        for (size_t k = vlmax; k > 0; --k) {
            x *= __riscv_vfmv_f_s_f64m1_f64(vtmp);
            vtmp = __riscv_vslidedown_vx_f64m1(vtmp, 1, k);
        }
        return x;
    }

    return 1.0;
}
