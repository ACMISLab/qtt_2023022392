/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7194
 * Dataset record id: teacher::codenet_acb502ccac932393_simple_seed::whitelist_strict_v1
 * sample_id: codenet_acb502ccac932393_simple_seed
 * split: val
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
void simple_seed_piecewise_distance_f32(float *restrict out,
                                       const float *restrict x,
                                       const float *restrict time,
                                       const float *restrict v,
                                       int n,
                                       int m)
{
    if (m <= 0 || n <= 0) return;

    for (int j = 0; j < m; ++j) {
        float a = x[j];
        float best = (a < 0.0f) ? -a : a;

        for (int i = 0; i < n; ++i) {
            float t0 = time[i];
            float t1 = time[i + 1];
            float vi = v[i];

            float d0 = t0 - a;
            float d1 = a - t1;
            float dist = (d0 > 0.0f) ? d0 : ((d1 > 0.0f) ? d1 : 0.0f);
            float val = vi + dist;

            best = (val < best) ? val : best;
        }

        {
            float tlast = time[n];
            float d = tlast - a;
            float val = (d < 0.0f) ? -d : d;
            best = (val < best) ? val : best;
        }

        out[j] = best;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_piecewise_distance_f32(float *restrict out, const float *restrict x, const float *restrict time, const float *restrict v, int n, int m)
{
    if (m <= 0 || n <= 0) return;

    const float inf = __builtin_inff();
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int j = 0; j < m; ++j) {
        float a = x[j];
        float best = __builtin_fabsf(a);

        vfloat32m1_t vbest = __riscv_vfmv_v_f_f32m1(inf, vlmax);
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vfloat32m1_t vt0 = __riscv_vle32_v_f32m1(time + i, vl);
            vfloat32m1_t vt1 = __riscv_vle32_v_f32m1(time + i + 1, vl);
            vfloat32m1_t vv = __riscv_vle32_v_f32m1(v + i, vl);

            vfloat32m1_t d0 = __riscv_vfsub_vf_f32m1(vt0, a, vl);
            vfloat32m1_t d1 = __riscv_vfrsub_vf_f32m1(vt1, a, vl); /* a - t1 */

            vfloat32m1_t dist = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vbool32_t md1 = __riscv_vmfgt_vf_f32m1_b32(d1, 0.0f, vl);
            dist = __riscv_vmerge_vvm_f32m1(dist, d1, md1, vl);
            vbool32_t md0 = __riscv_vmfgt_vf_f32m1_b32(d0, 0.0f, vl);
            dist = __riscv_vmerge_vvm_f32m1(dist, d0, md0, vl);

            vfloat32m1_t val = __riscv_vfadd_vv_f32m1(vv, dist, vl);
            vbest = __riscv_vfmin_vv_f32m1(vbest, val, vl);
            i += (int)vl;
        }

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(inf, 1);
        vfloat32m1_t vred = __riscv_vfredmin_vs_f32m1_f32m1(vbest, vinit, vlmax);
        float best_vec = __riscv_vfmv_f_s_f32m1_f32(vred);
        best = (best_vec < best) ? best_vec : best;

        {
            float tlast = time[n];
            float d = tlast - a;
            float val = __builtin_fabsf(d);
            best = (val < best) ? val : best;
        }

        out[j] = best;
    }
}
