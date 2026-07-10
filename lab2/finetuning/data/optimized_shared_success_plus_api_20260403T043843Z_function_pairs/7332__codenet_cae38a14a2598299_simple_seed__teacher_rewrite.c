/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7332
 * Dataset record id: teacher::codenet_cae38a14a2598299_simple_seed::whitelist_strict_v1
 * sample_id: codenet_cae38a14a2598299_simple_seed
 * split: test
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
float simple_seed(float *a, int n, float x) {
    float mod = 10.0f;
    float best = (n > 0) ? a[0] : 0.0f;
    while (mod <= x) {
        float next_mod = mod * 10.0f;
        int last = (next_mod > x);
        float cap = next_mod - 1.0f;
        for (int i = 0; i < n; ++i) {
            float v = a[i];
            if (v >= mod) {
                int q = (int)(v / mod);
                v = (float)q * mod + mod - 1.0f;
            }
            if (last && v > cap) v = cap;
            a[i] = v;
            if (mod == 10.0f && i == 0) best = v;
            else if (v < best) best = v;
        }
        mod = next_mod;
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float simple_seed(float *a, int n, float x)
{
    float mod = 10.0f;
    float best = (n > 0) ? a[0] : 0.0f;

    while (mod <= x) {
        float next_mod = mod * 10.0f;
        int last = (next_mod > x);
        float cap = next_mod - 1.0f;

        int i = 0;
        if (mod == 10.0f && n > 0) {
            float v0 = a[0];
            if (v0 >= mod) {
                int q0 = (int)(v0 / mod);
                v0 = (float)q0 * mod + mod - 1.0f;
            }
            if (last && v0 > cap)
                v0 = cap;
            a[0] = v0;
            best = v0;
            i = 1;
        }

        if (i < n) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
            vfloat32m1_t vmin_acc =
                __riscv_vfmv_v_f_f32m1(__builtin_inff(), vlmax);

            for (; i < n; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(a + i, vl);

                vbool32_t m_ge = __riscv_vmfge_vf_f32m1_b32(v, mod, vl);
                vfloat32m1_t vdiv = __riscv_vfdiv_vf_f32m1(v, mod, vl);
                vint32m1_t q = __riscv_vfcvt_rtz_x_f_v_i32m1(vdiv, vl);
                vfloat32m1_t qf = __riscv_vfcvt_f_x_v_f32m1(q, vl);
                vfloat32m1_t vnew = __riscv_vfmul_vf_f32m1(qf, mod, vl);
                vnew = __riscv_vfadd_vf_f32m1(vnew, mod - 1.0f, vl);
                v = __riscv_vmerge_vvm_f32m1(v, vnew, m_ge, vl);

                if (last) {
                    vbool32_t m_gt = __riscv_vmfgt_vf_f32m1_b32(v, cap, vl);
                    vfloat32m1_t vcap = __riscv_vfmv_v_f_f32m1(cap, vl);
                    v = __riscv_vmerge_vvm_f32m1(v, vcap, m_gt, vl);
                }

                __riscv_vse32_v_f32m1(a + i, v, vl);

                vbool32_t m_lt = __riscv_vmflt_vv_f32m1_b32(v, vmin_acc, vl);
                vmin_acc = __riscv_vmerge_vvm_f32m1(vmin_acc, v, m_lt, vl);

                i += (int)vl;
            }

            vfloat32m1_t init = __riscv_vfmv_v_f_f32m1(__builtin_inff(), vlmax);
            vfloat32m1_t red =
                __riscv_vfredmin_vs_f32m1_f32m1(vmin_acc, init, vlmax);
            float min_val = __riscv_vfmv_f_s_f32m1_f32(red);
            if (!(best != best)) {
                if (min_val < best)
                    best = min_val;
            }
        }

        mod = next_mod;
    }

    return best;
}
