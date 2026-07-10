/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4109
 * Dataset record id: teacher::codenet_9db78591ede81e39_simple_seed::grounded_direct_v1
 * sample_id: codenet_9db78591ede81e39_simple_seed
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
double powr(const double *restrict in, double *restrict out, int n, int b) {
    for (int i = 0; i < n; ++i) {
        double a = in[i];
        double rt = 1.0;
        int e = b;
        while (e) {
            rt *= (e & 1) ? a : 1.0;
            a *= a;
            e >>= 1;
        }
        out[i] = rt;
    }
    return 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double powr(const double *restrict in, double *restrict out, int n, int b)
{
    if (b == 0) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
            __riscv_vse64_v_f64m1(out + i, vone, vl);
            i += (int)vl;
        }
        return 0.0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t va = __riscv_vle64_v_f64m1(in + i, vl);
        vfloat64m1_t vrt = __riscv_vfmv_v_f_f64m1(1.0, vl);

        int e = b;
        while (e) {
            if (e & 1) {
                vrt = __riscv_vfmul_vv_f64m1(vrt, va, vl);
            }
            va = __riscv_vfmul_vv_f64m1(va, va, vl);
            e >>= 1;
        }

        __riscv_vse64_v_f64m1(out + i, vrt, vl);
        i += (int)vl;
    }
    return 0.0;
}
