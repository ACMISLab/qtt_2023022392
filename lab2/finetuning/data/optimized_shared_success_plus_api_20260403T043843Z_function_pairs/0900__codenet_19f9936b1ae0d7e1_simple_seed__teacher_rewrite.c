/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0900
 * Dataset record id: teacher::codenet_19f9936b1ae0d7e1_simple_seed::grounded_direct_v1
 * sample_id: codenet_19f9936b1ae0d7e1_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(float *restrict out, int n, double k) {
    if (n <= 0) return 0.0;

    const double inv_n = 1.0 / (double)n;
    double res = 0.0;

    for (int i = 1; i <= n; ++i) {
        double base = inv_n;
        double eye = (double)i;
        while (eye < k) {
            base *= 0.5;
            eye *= 2.0;
        }
        out[i - 1] = (float)base;
        res += base;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(float *restrict out, int n, double k)
{
    if (n <= 0) return 0.0;

    const double inv_n = 1.0 / (double)n;

    const size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    const vfloat64m2_t vzero = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
    vfloat64m2_t vacc = vzero;

    for (int idx = 0; idx < n; ) {
        const size_t vl = __riscv_vsetvl_e64m2((size_t)(n - idx));

        const vuint64m2_t vid = __riscv_vid_v_u64m2(vl);
        const vfloat64m2_t vid_f = __riscv_vfcvt_f_xu_v_f64m2(vid, vl);
        vfloat64m2_t veye = __riscv_vfadd_vf_f64m2(vid_f, (double)(idx + 1), vl);
        vfloat64m2_t vbase = __riscv_vfmv_v_f_f64m2(inv_n, vl);

        vbool32_t m = __riscv_vmflt_vf_f64m2_b32(veye, k, vl);
        while (__riscv_vcpop_m_b32(m, vl) != 0) {
            const vfloat64m2_t veye2 = __riscv_vfmul_vf_f64m2(veye, 2.0, vl);
            const vfloat64m2_t vbase2 = __riscv_vfmul_vf_f64m2(vbase, 0.5, vl);
            veye = __riscv_vmerge_vvm_f64m2(veye, veye2, m, vl);
            vbase = __riscv_vmerge_vvm_f64m2(vbase, vbase2, m, vl);
            m = __riscv_vmflt_vf_f64m2_b32(veye, k, vl);
        }

        const vfloat32m1_t vout = __riscv_vfncvt_f_f_w_f32m1(vbase, vl);
        __riscv_vse32_v_f32m1(out + idx, vout, vl);

        vacc = __riscv_vfadd_vv_f64m2(vacc, vbase, vl);
        idx += (int)vl;
    }

    const vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    const vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero1, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
