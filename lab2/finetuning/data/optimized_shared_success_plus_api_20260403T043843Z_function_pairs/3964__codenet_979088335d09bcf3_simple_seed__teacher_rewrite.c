/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3964
 * Dataset record id: teacher::codenet_979088335d09bcf3_simple_seed::grounded_direct_v1
 * sample_id: codenet_979088335d09bcf3_simple_seed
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
void simple_seed(double *restrict out, const double *restrict in, int n, unsigned int b)
{
    int i = 0;
    while (i < n) {
        double a = in[i];
        unsigned int exp = b;
        double res = 1.0;

        while (exp) {
            res *= (exp & 1u) ? a : 1.0;
            a *= a;
            exp >>= 1;
        }

        out[i] = res;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(double *restrict out, const double *restrict in, int n, unsigned int b)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));
        vfloat64m2_t vbase = __riscv_vle64_v_f64m2(in + i, vl);
        vfloat64m2_t vres = __riscv_vfmv_v_f_f64m2(1.0, vl);

        unsigned int exp = b;
        while (exp) {
            if (exp & 1u) {
                vres = __riscv_vfmul_vv_f64m2(vres, vbase, vl);
            }
            vbase = __riscv_vfmul_vv_f64m2(vbase, vbase, vl);
            exp >>= 1;
        }

        __riscv_vse64_v_f64m2(out + i, vres, vl);
        i += (int)vl;
    }
}
