/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5894
 * Dataset record id: teacher::codenet_f9917d97272d54f5_simple_seed::grounded_direct_v1
 * sample_id: codenet_f9917d97272d54f5_simple_seed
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
        long long y = 10;
        long long len = 1;
        long long sum = 0;
        long long ret = x;

        while (y <= x) {
            y = (y << 1) + (y << 3);
            ++len;
        }
        while (len--) {
            y /= 10;
            sum += x / y;
            x %= y;
        }

        out[i] = (double)ret / (double)sum;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void cal(const long long *restrict in, double *restrict out, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t vorig = __riscv_vle64_v_i64m1((const int64_t *)(in + i), vl);

        vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(vorig, 0, vl);
        vint64m1_t vx = __riscv_vmax_vx_i64m1(vorig, 0, vl);

        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);
        vsum = __riscv_vadd_vv_i64m1_m(mneg, vsum, vorig, vl);

        vbool64_t m = __riscv_vmsne_vx_i64m1_b64(vx, 0, vl);
        while (__riscv_vcpop_m_b64(m, vl) != 0) {
            vint64m1_t vrem = __riscv_vrem_vx_i64m1(vx, 10, vl);
            vsum = __riscv_vadd_vv_i64m1_m(m, vsum, vrem, vl);
            vx = __riscv_vdiv_vx_i64m1_m(m, vx, 10, vl);
            m = __riscv_vmsne_vx_i64m1_b64(vx, 0, vl);
        }

        vfloat64m1_t vret = __riscv_vfcvt_f_x_v_f64m1(vorig, vl);
        vfloat64m1_t vden = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        vfloat64m1_t vout = __riscv_vfdiv_vv_f64m1(vret, vden, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);

        i += (int)vl;
    }
}
