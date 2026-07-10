/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6315
 * Dataset record id: teacher::codenet_32e863f5901abfea_simple_seed::skeleton_first_v1
 * sample_id: codenet_32e863f5901abfea_simple_seed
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
void cal(const long long *restrict in, double *restrict out, int n) {
    int i = 0;
    while (i < n) {
        long long x = in[i];
        long long y = x;
        long long ret = 0;
        while (x) {
            ret += x % 10;
            x /= 10;
        }
        out[i] = (double)y / (double)ret;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void cal(const long long *restrict in, double *restrict out, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(in + i), vl);
        vint64m1_t vy = vx;
        vint64m1_t vret = __riscv_vmv_v_x_i64m1((int64_t)0, vl);

        for (int k = 0; k < 19; k++) {
            vint64m1_t vrem = __riscv_vrem_vx_i64m1(vx, (int64_t)10, vl);
            vret = __riscv_vadd_vv_i64m1(vret, vrem, vl);
            vx = __riscv_vdiv_vx_i64m1(vx, (int64_t)10, vl);
        }

        vfloat64m1_t f_y = __riscv_vfcvt_f_x_v_f64m1(vy, vl);
        vfloat64m1_t f_ret = __riscv_vfcvt_f_x_v_f64m1(vret, vl);
        vfloat64m1_t f_out = __riscv_vfdiv_vv_f64m1(f_y, f_ret, vl);

        __riscv_vse64_v_f64m1(out + i, f_out, vl);
        i += (int)vl;
    }
}
