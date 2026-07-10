/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2834
 * Dataset record id: teacher::codenet_6825c31866f184db_simple_seed::grounded_direct_v1
 * sample_id: codenet_6825c31866f184db_simple_seed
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
void div_digit_sum_array_f64(const long long *restrict x, double *restrict y, int n) {
    for (int i = 0; i < n; ++i) {
        long long t = x[i];
        long long tmp = (t > 0) ? t : 0;
        int sum = 0;

        int k = 0;
        while (k < 19) {
            sum += (int)(tmp % 10);
            tmp /= 10;
            ++k;
        }

        y[i] = (double)t / (double)sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void div_digit_sum_array_f64(const long long *restrict x, double *restrict y, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(x + i), vl);
        vint64m1_t vtmp = __riscv_vmax_vx_i64m1(vx, (int64_t)0, vl);
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

        for (int k = 0; k < 19; ++k) {
            vint64m1_t vrem = __riscv_vrem_vx_i64m1(vtmp, (int64_t)10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vrem, vl);
            vtmp = __riscv_vdiv_vx_i64m1(vtmp, (int64_t)10, vl);
        }

        vfloat64m1_t vt = __riscv_vfcvt_f_x_v_f64m1(vx, vl);
        vfloat64m1_t vsumd = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        vfloat64m1_t vy = __riscv_vfdiv_vv_f64m1(vt, vsumd, vl);
        __riscv_vse64_v_f64m1(y + i, vy, vl);

        i += (int)vl;
    }
}
