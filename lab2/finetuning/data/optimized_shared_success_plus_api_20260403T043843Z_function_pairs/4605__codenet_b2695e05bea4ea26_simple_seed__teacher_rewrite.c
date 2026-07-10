/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4605
 * Dataset record id: teacher::codenet_b2695e05bea4ea26_simple_seed::grounded_direct_v1
 * sample_id: codenet_b2695e05bea4ea26_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double simple_seed(const float *v, const float *t, float *u, int n) {
    if (n <= 0) return 0.0;
    u[0] = v[0];
    double ans = 0.0;
    for (int i = 1; i < n; ++i) {
        float d = v[i] - v[i - 1];
        float ad = d < 0.0f ? -d : d;
        float tt = t[i] < 0.0f ? -t[i] : t[i];
        float over = ad - tt;
        ans += (double)(over > 0.0f ? over : 0.0f);
        u[i] = v[i];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const float *v, const float *t, float *u, int n)
{
    if (n <= 0) return 0.0;
    u[0] = v[0];

    if (n <= 1) return 0.0;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)(n - 1));
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int i = 1; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vc = __riscv_vle32_v_f32m1(v + i, vl);
        vfloat32m1_t vp = __riscv_vle32_v_f32m1(v + i - 1, vl);
        vfloat32m1_t vt = __riscv_vle32_v_f32m1(t + i, vl);

        vfloat32m1_t vd = __riscv_vfsub_vv_f32m1(vc, vp, vl);
        vfloat32m1_t vad = __riscv_vfabs_v_f32m1(vd, vl);
        vfloat32m1_t vtt = __riscv_vfabs_v_f32m1(vt, vl);
        vfloat32m1_t vover = __riscv_vfsub_vv_f32m1(vad, vtt, vl);
        vover = __riscv_vfmax_vf_f32m1(vover, 0.0f, vl);

        __riscv_vse32_v_f32m1(u + i, vc, vl);

        vfloat64m2_t vover64 = __riscv_vfwcvt_f_f_v_f64m2(vover, vl);
        vacc = __riscv_vfadd_vv_f64m2(vacc, vover64, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
