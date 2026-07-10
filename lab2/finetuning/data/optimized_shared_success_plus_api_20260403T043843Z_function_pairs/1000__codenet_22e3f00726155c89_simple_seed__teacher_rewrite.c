/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1000
 * Dataset record id: teacher::codenet_22e3f00726155c89_simple_seed::grounded_direct_v1
 * sample_id: codenet_22e3f00726155c89_simple_seed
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
void rvv_seed_digit_sum_ratio_fp_v1(const long long *restrict in, double *restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        long long x = in[i];
        long long s = 0;
        long long n_ = x;
        for (int k = 0; k < 19; ++k) {
            long long nz = (n_ != 0);
            s += (n_ % 10) * nz;
            n_ /= 10;
        }
        out[i] = (double)s / (double)x;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_digit_sum_ratio_fp_v1(const long long *restrict in, double *restrict out, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(in + i), vl);

        vint64m1_t vn = vx;
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
        for (int k = 0; k < 19; ++k) {
            vint64m1_t vdig = __riscv_vrem_vx_i64m1(vn, 10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vdig, vl);
            vn = __riscv_vdiv_vx_i64m1(vn, 10, vl);
        }

        vfloat64m1_t vsum_f = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        vfloat64m1_t vx_f = __riscv_vfcvt_f_x_v_f64m1(vx, vl);
        vfloat64m1_t vratio = __riscv_vfdiv_vv_f64m1(vsum_f, vx_f, vl);
        __riscv_vse64_v_f64m1(out + i, vratio, vl);

        i += (int)vl;
    }
}
