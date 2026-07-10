/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5823
 * Dataset record id: teacher::codenet_f3c70e3f7bb44dbc_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3c70e3f7bb44dbc_simple_seed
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
void codenet_simple_seed_fp_v1(const long long *restrict x, double *restrict out, int n) {
    int i = 0;
    while (i < n) {
        long long sum = 0;
        long long d = x[i];

        int k = 0;
        while (k < 19) {
            sum += (d % 10);
            d /= 10;
            ++k;
        }

        out[i] = (double)x[i] / (double)sum;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const long long *restrict x, double *restrict out, int n) {
    if (n <= 0) return;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(x + i), vl);
        vint64m1_t vd = vx;
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

        for (int k = 0; k < 19; ++k) {
            vint64m1_t vdigit = __riscv_vrem_vx_i64m1(vd, (int64_t)10, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vdigit, vl);
            vd = __riscv_vdiv_vx_i64m1(vd, (int64_t)10, vl);
        }

        vfloat64m1_t vxd = __riscv_vfcvt_f_x_v_f64m1(vx, vl);
        vfloat64m1_t vsumd = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        vfloat64m1_t vq = __riscv_vfdiv_vv_f64m1(vxd, vsumd, vl);
        __riscv_vse64_v_f64m1(out + i, vq, vl);

        i += (int)vl;
    }
}
