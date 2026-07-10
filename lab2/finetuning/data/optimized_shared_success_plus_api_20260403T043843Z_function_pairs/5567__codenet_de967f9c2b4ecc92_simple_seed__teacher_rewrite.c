/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5567
 * Dataset record id: teacher::codenet_de967f9c2b4ecc92_simple_seed::grounded_direct_v1
 * sample_id: codenet_de967f9c2b4ecc92_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const double *restrict in, double *restrict out, int n, int significant_digits)
{
    for (int idx = 0; idx < n; ++idx) {
        const double number = in[idx];
        double result = 0.0;
        double digitsOffset = 1.0;

        for (int d = 0; d < significant_digits + 1; ++d) {
            double candidate = result + digitsOffset;
            while (number >= candidate * candidate) {
                result = candidate;
                candidate = result + digitsOffset;
            }
            digitsOffset /= 10.0;
        }

        out[idx] = result;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const double *restrict in, double *restrict out, int n, int significant_digits)
{
    if (n <= 0) return;
    const int digit_iters = significant_digits + 1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vnum = __riscv_vle64_v_f64m1(in + i, vl);
        vfloat64m1_t vres = __riscv_vfmv_v_f_f64m1(0.0, vl);

        double digitsOffset = 1.0;
        for (int d = 0; d < digit_iters; ++d) {
            vfloat64m1_t vcand = __riscv_vfadd_vf_f64m1(vres, digitsOffset, vl);
            for (;;) {
                vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vcand, vcand, vl);
                vbool64_t m = __riscv_vmfge_vv_f64m1_b64(vnum, vsq, vl);
                if (__riscv_vfirst_m_b64(m, vl) < 0) break;

                vres = __riscv_vmerge_vvm_f64m1(vres, vcand, m, vl);
                vfloat64m1_t vcand_inc =
                    __riscv_vfadd_vf_f64m1(vcand, digitsOffset, vl);
                vcand = __riscv_vmerge_vvm_f64m1(vcand, vcand_inc, m, vl);
            }
            digitsOffset *= 0.1;
        }

        __riscv_vse64_v_f64m1(out + i, vres, vl);
        i += (int)vl;
    }
}
