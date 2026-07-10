/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0937
 * Dataset record id: teacher::codenet_1cb6e0db4bf89e99_simple_seed::grounded_direct_v1
 * sample_id: codenet_1cb6e0db4bf89e99_simple_seed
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
void calc(const long long *restrict x, double *restrict out, int n) {
    int i = 0;
    while (i < n) {
        long long y = x[i];
        long long z = 0;
        while (y) {
            z += y % 10;
            y /= 10;
        }
        out[i] = (z != 0) ? ((double)x[i] / (double)z) : 0.0;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc(const long long *restrict x, double *restrict out, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(x + i), vl);

        vint64m1_t y = vx;
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);

        for (;;) {
            vbool64_t my = __riscv_vmsne_vx_i64m1_b64(y, 0, vl);
            if (__riscv_vcpop_m_b64(my, vl) == 0) break;
            vint64m1_t r = __riscv_vrem_vx_i64m1(y, 10, vl);
            z = __riscv_vadd_vv_i64m1(z, r, vl);
            y = __riscv_vdiv_vx_i64m1(y, 10, vl);
        }

        vbool64_t mz = __riscv_vmsne_vx_i64m1_b64(z, 0, vl);

        vfloat64m1_t vxf = __riscv_vfcvt_f_x_v_f64m1(vx, vl);
        vfloat64m1_t vzf = __riscv_vfcvt_f_x_v_f64m1(z, vl);
        vfloat64m1_t vq = __riscv_vfdiv_vv_f64m1(vxf, vzf, vl);

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vout = __riscv_vmerge_vvm_f64m1(vzero, vq, mz, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);

        i += (int)vl;
    }
}
