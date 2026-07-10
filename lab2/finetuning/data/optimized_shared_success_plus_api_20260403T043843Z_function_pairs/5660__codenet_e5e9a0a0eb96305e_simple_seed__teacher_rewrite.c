/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5660
 * Dataset record id: teacher::codenet_e5e9a0a0eb96305e_simple_seed::grounded_direct_v1
 * sample_id: codenet_e5e9a0a0eb96305e_simple_seed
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
double simple_seed(const float *a, const float *prev, float *out, int n){
    double ans = 0.0;
    if(n <= 0) return ans;
    float v0 = prev[0] * (1.0f - a[0]);
    out[0] = v0;
    ans += (double)v0;
    for(int i = 1; i < n; ++i){
        float ai = a[i];
        float vi = prev[i] * (1.0f - ai) + prev[i - 1] * ai;
        out[i] = vi;
        ans += (double)vi;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const float *a, const float *prev, float *out, int n)
{
    if (n <= 0) return 0.0;

    if (n > 1) {
        uintptr_t bytes = (uintptr_t)(unsigned int)n * (uintptr_t)sizeof(float);
        uintptr_t a0 = (uintptr_t)(const void *)a, a1 = a0 + bytes;
        uintptr_t p0 = (uintptr_t)(const void *)prev, p1 = p0 + bytes;
        uintptr_t o0 = (uintptr_t)(const void *)out, o1 = o0 + bytes;

        if (((o0 < a1) && (a0 < o1)) || ((o0 < p1) && (p0 < o1))) {
            double ans_s = 0.0;
            float v0s = prev[0] * (1.0f - a[0]);
            out[0] = v0s;
            ans_s += (double)v0s;
            for (int i = 1; i < n; ++i) {
                float ai = a[i];
                float vi = prev[i] * (1.0f - ai) + prev[i - 1] * ai;
                out[i] = vi;
                ans_s += (double)vi;
            }
            return ans_s;
        }
    }

    float v0 = prev[0] * (1.0f - a[0]);
    out[0] = v0;
    double ans = (double)v0;
    if (n == 1) return ans;

    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vfloat64m8_t vsum = __riscv_vfmv_v_f_f64m8(0.0, vlmax);

    for (int i = 1; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));

        vfloat32m4_t vai = __riscv_vle32_v_f32m4(a + i, vl);
        vfloat32m4_t vprev_i = __riscv_vle32_v_f32m4(prev + i, vl);
        vfloat32m4_t vprev_im1 = __riscv_vle32_v_f32m4(prev + i - 1, vl);

        vfloat32m4_t vnegai = __riscv_vfmul_vf_f32m4(vai, -1.0f, vl);
        vfloat32m4_t vone_minus_ai = __riscv_vfadd_vf_f32m4(vnegai, 1.0f, vl);

        vfloat32m4_t term1 = __riscv_vfmul_vv_f32m4(vprev_i, vone_minus_ai, vl);
        vfloat32m4_t term2 = __riscv_vfmul_vv_f32m4(vprev_im1, vai, vl);
        vfloat32m4_t vout = __riscv_vfadd_vv_f32m4(term1, term2, vl);

        __riscv_vse32_v_f32m4(out + i, vout, vl);

        vfloat64m8_t vout64 = __riscv_vfwcvt_f_f_v_f64m8(vout, vl);
        vsum = __riscv_vfadd_vv_f64m8(vsum, vout64, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m8_f64m1(vsum, vzero, vlmax);
    ans += __riscv_vfmv_f_s_f64m1_f64(vred);
    return ans;
}
