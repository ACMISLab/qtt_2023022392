/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4657
 * Dataset record id: teacher::codenet_b43d70efe4978c0b_simple_seed::grounded_direct_v1
 * sample_id: codenet_b43d70efe4978c0b_simple_seed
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
double calcArea_fp(const float *restrict height, int startposition, int endposition) {
    double area = 0.0;
    float base = height[startposition];
    for (int m = startposition; m < endposition; ++m) {
        float hm = height[m];
        float hn = height[m + 1];
        float diff = base - hn;
        diff = (diff < 0.0f) ? -diff : diff;
        double adj = (hm > hn) ? -0.5 : ((hm < hn) ? 0.5 : 0.0);
        area += (double)diff + adj;
    }
    return area;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double calcArea_fp(const float *restrict height, int startposition, int endposition)
{
    float base = height[startposition];

    int n = endposition - startposition;
    if (n <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vbase = __riscv_vfmv_v_f_f32m1(base, vlmax);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const float *p = height + startposition + i;
        vfloat32m1_t vhm = __riscv_vle32_v_f32m1(p, vl);
        vfloat32m1_t vhn = __riscv_vle32_v_f32m1(p + 1, vl);

        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vbase, vhn, vl);
        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vdiff, vl);

        vbool32_t m_gt = __riscv_vmfgt_vv_f32m1_b32(vhm, vhn, vl);
        vbool32_t m_lt = __riscv_vmflt_vv_f32m1_b32(vhm, vhn, vl);
        vfloat32m1_t vadj = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vadj = __riscv_vfmerge_vfm_f32m1(vadj, -0.5f, m_gt, vl);
        vadj = __riscv_vfmerge_vfm_f32m1(vadj, 0.5f, m_lt, vl);

        vfloat64m2_t vabs64 = __riscv_vfwcvt_f_f_v_f64m2(vabs, vl);
        vfloat64m2_t vadj64 = __riscv_vfwcvt_f_f_v_f64m2(vadj, vl);
        vfloat64m2_t vcontrib = __riscv_vfadd_vv_f64m2(vabs64, vadj64, vl);

        vacc = __riscv_vfadd_vv_f64m2(vacc, vcontrib, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vres);
}
