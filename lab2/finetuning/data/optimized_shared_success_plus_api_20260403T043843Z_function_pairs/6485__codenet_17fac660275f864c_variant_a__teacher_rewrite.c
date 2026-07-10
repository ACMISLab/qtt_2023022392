/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6485
 * Dataset record id: teacher::codenet_17fac660275f864c_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_17fac660275f864c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
double stride_conditional_reduce(const double *input, double *state, const int *flags, int n, int stride) {
    if (!input || !state || !flags || n <= 0 || stride <= 0) {
        return 0.0;
    }

    double sum = 0.0;
    for (int offset = 0; offset < stride; ++offset) {
        for (int i = offset; i < n; i += stride) {
            double x = *(input + i);
            double s = *(state + i);

            if (*(flags + i) != 0) {
                s = 0.75 * s + x;
            } else {
                s = s - 0.25 * x;
            }

            if (s > 1.0) {
                s -= 0.5;
            } else if (s < -1.0) {
                s += 0.5;
            }

            *(state + i) = s;
            sum += s;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double stride_conditional_reduce(const double *input, double *state, const int *flags, int n, int stride)
{
    if (!input || !state || !flags || n <= 0 || stride <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);

    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vacc = vzero;

    for (int i = 0; i < n; i += (int)vlmax) {
        int remaining = n - i;
        int chunk = (int)vlmax;
        if (chunk > remaining) {
            chunk = remaining;
        }

        vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, (unsigned)chunk, vlmax);

        vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(m, input + i, vlmax);
        vfloat64m1_t vs = __riscv_vle64_v_f64m1_m(m, state + i, vlmax);
        vint32mf2_t vf = __riscv_vle32_v_i32mf2_m(m, (const int32_t *)(flags + i), vlmax);

        vx = __riscv_vmerge_vvm_f64m1(vzero, vx, m, vlmax);
        vs = __riscv_vmerge_vvm_f64m1(vzero, vs, m, vlmax);
        vf = __riscv_vmerge_vvm_i32mf2(__riscv_vmv_v_x_i32mf2(0, vlmax), vf, m, vlmax);

        vbool64_t mflag = __riscv_vmsne_vx_i32mf2_b64(vf, 0, vlmax);

        vfloat64m1_t vtrue = __riscv_vfadd_vv_f64m1(__riscv_vfmul_vf_f64m1(vs, 0.75, vlmax), vx, vlmax);
        vfloat64m1_t vfalse = __riscv_vfsub_vv_f64m1(vs, __riscv_vfmul_vf_f64m1(vx, 0.25, vlmax), vlmax);
        vfloat64m1_t vout = __riscv_vmerge_vvm_f64m1(vfalse, vtrue, mflag, vlmax);

        vbool64_t mgt = __riscv_vmfgt_vf_f64m1_b64(vout, 1.0, vlmax);
        vbool64_t mlt = __riscv_vmflt_vf_f64m1_b64(vout, -1.0, vlmax);
        vout = __riscv_vfsub_vf_f64m1_m(mgt, vout, 0.5, vlmax);
        vout = __riscv_vfadd_vf_f64m1_m(mlt, vout, 0.5, vlmax);

        __riscv_vse64_v_f64m1_m(m, state + i, vout, vlmax);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vout, vlmax);
    }

    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
