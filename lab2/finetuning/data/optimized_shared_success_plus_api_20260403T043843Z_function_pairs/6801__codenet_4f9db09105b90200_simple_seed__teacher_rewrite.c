/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6801
 * Dataset record id: teacher::codenet_4f9db09105b90200_simple_seed::grounded_direct_v1
 * sample_id: codenet_4f9db09105b90200_simple_seed
 * split: val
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
void codenet_simple_seed_fp_v1_simple_seed(const long long *restrict xs, double *restrict ys, int n) {
    for (int i = 0; i < n; ++i) {
        long long x = xs[i];
        long long sum = 0;
        long long t = x;
        while (x) {
            sum += x % 10;
            x /= 10;
        }
        ys[i] = (double)t / (double)sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const long long *restrict xs, double *restrict ys, int n)
{
    if (n <= 0) return;

    const size_t n_u = (size_t)n;
    const long *restrict xs_l = (const long *restrict)xs;
    size_t i = 0;
    while (i < n_u) {
        const size_t vl = __riscv_vsetvl_e64m1(n_u - i);

        const vint64m1_t vt = __riscv_vle64_v_i64m1(xs_l + i, vl);
        vint64m1_t vx = vt;
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

        for (int k = 0; k < 19; ++k) {
            const vint64m1_t vdig = __riscv_vrem_vx_i64m1(vx, 10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vdig, vl);
            vx = __riscv_vdiv_vx_i64m1(vx, 10, vl);
        }

        const vfloat64m1_t vt_f = __riscv_vfcvt_f_x_v_f64m1(vt, vl);
        const vfloat64m1_t vsum_f = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        const vfloat64m1_t vy = __riscv_vfdiv_vv_f64m1(vt_f, vsum_f, vl);
        __riscv_vse64_v_f64m1(ys + i, vy, vl);
        i += vl;
    }
}
