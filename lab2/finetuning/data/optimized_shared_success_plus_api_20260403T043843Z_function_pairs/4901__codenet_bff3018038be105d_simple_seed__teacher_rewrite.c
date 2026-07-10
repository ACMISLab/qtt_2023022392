/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4901
 * Dataset record id: teacher::codenet_bff3018038be105d_simple_seed::grounded_direct_v1
 * sample_id: codenet_bff3018038be105d_simple_seed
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
double codenet_simple_seed_fp_v1(int a, int b, int n, const double *restrict arr, double *restrict memo, int memo_stride)
{
    if (b == 0) {
        double res = 1.0;
        for (int i = a; i < n; ++i)
            res *= (1.0 - arr[i]);
        memo[a * memo_stride + b] = res;
        return res;
    }
    return memo[a * memo_stride + b];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(int a, int b, int n, const double *restrict arr, double *restrict memo, int memo_stride)
{
    if (b == 0) {
        double res = 1.0;
        if (a < n) {
            const size_t remaining0 = (size_t)(n - a);
            const size_t vl = __riscv_vsetvl_e64m1(remaining0);
            const int vl_i = (int)vl;
            const int vec_end = n - (int)(remaining0 % vl);

            vfloat64m1_t acc = __riscv_vfmv_v_f_f64m1(1.0, vl);
            const vfloat64m1_t ones = __riscv_vfmv_v_f_f64m1(1.0, vl);

            for (int i = a; i < vec_end; i += vl_i) {
                vfloat64m1_t x = __riscv_vle64_v_f64m1(&arr[i], vl);
                vfloat64m1_t one_minus = __riscv_vfsub_vv_f64m1(ones, x, vl);
                acc = __riscv_vfmul_vv_f64m1(acc, one_minus, vl);
            }

            res = __riscv_vfmv_f_s_f64m1_f64(acc);
            for (int k = 1; k < vl_i; k++) {
                vfloat64m1_t shifted = __riscv_vslidedown_vx_f64m1(acc, (size_t)k, vl);
                res *= __riscv_vfmv_f_s_f64m1_f64(shifted);
            }

            for (int i = vec_end; i < n; i++) {
                res *= (1.0 - arr[i]);
            }
        }
        memo[a * memo_stride + b] = res;
        return res;
    }
    return memo[a * memo_stride + b];
}
