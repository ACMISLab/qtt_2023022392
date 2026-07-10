/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2728
 * Dataset record id: teacher::codenet_64ce512186f363ba_simple_seed::grounded_direct_v1
 * sample_id: codenet_64ce512186f363ba_simple_seed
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
void rvv_seed_pow_n_f64(double *restrict out, const double *restrict in, int len, int n)
{
    for (int i = 0; i < len; ++i) {
        double y = 1.0;
        double x = in[i];
        for (int k = 0; k < n; ++k) {
            y *= x;
        }
        out[i] = y;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_pow_n_f64(double *restrict out, const double *restrict in, int len, int n)
{
    if (len <= 0) {
        return;
    }

    if (n <= 0) {
        for (int i = 0; i < len; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(len - i));
            vfloat64m1_t vy = __riscv_vfmv_v_f_f64m1(1.0, vl);
            __riscv_vse64_v_f64m1(out + i, vy, vl);
            i += (int)vl;
        }
        return;
    }

    if (n == 1) {
        for (int i = 0; i < len; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(len - i));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(in + i, vl);
            __riscv_vse64_v_f64m1(out + i, vx, vl);
            i += (int)vl;
        }
        return;
    }

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(len - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(in + i, vl);
        vfloat64m1_t vy = vx;

        for (int k = 1; k < n; ++k) {
            vy = __riscv_vfmul_vv_f64m1(vy, vx, vl);
        }

        __riscv_vse64_v_f64m1(out + i, vy, vl);
        i += (int)vl;
    }
}
