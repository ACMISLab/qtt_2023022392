/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5889
 * Dataset record id: teacher::codenet_f8eac7327131b097_simple_seed::grounded_direct_v1
 * sample_id: codenet_f8eac7327131b097_simple_seed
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
void chet(const long long *restrict xs, float *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        long long x = xs[i];
        int sum = 0;
        while (x > 0) {
            sum += (int)(x % 10);
            x /= 10;
        }
        out[i] = (float)sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void chet(const long long *restrict xs, float *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(xs + i), vl);
        vx = __riscv_vmax_vx_i64m1(vx, (int64_t)0, vl);

        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
        for (int k = 0; k < 19; ++k) {
            vint64m1_t vrem = __riscv_vrem_vx_i64m1(vx, (int64_t)10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vrem, vl);
            vx = __riscv_vdiv_vx_i64m1(vx, (int64_t)10, vl);
        }

        vfloat32mf2_t vout = __riscv_vfncvt_f_x_w_f32mf2(vsum, vl);
        __riscv_vse32_v_f32mf2(out + i, vout, vl);

        i += (int)vl;
    }
}
