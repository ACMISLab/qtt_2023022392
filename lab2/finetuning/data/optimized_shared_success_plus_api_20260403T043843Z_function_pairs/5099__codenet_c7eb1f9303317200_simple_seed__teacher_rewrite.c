/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5099
 * Dataset record id: teacher::codenet_c7eb1f9303317200_simple_seed::grounded_direct_v1
 * sample_id: codenet_c7eb1f9303317200_simple_seed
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
void s(const long long *restrict xs, double *restrict out, int n) {
    int i = 0;
    while (i < n) {
        long long x = xs[i];
        long long y = x;
        int ret = 0;

        for (int k = 0; k < 19; ++k) {
            ret += (int)(x % 10ll);
            x /= 10ll;
        }

        out[i] = (double)y / (double)ret;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void s(const long long *restrict xs, double *restrict out, int n)
{
    if (n <= 0)
        return;

    size_t i = 0;
    const size_t nn = (size_t)n;
    const long *xsl = (const long *)(const void *)xs;

    while (i < nn) {
        const size_t vl = __riscv_vsetvl_e64m1(nn - i);

        vint64m1_t vx = __riscv_vle64_v_i64m1(xsl + i, vl);
        const vint64m1_t vy = vx;
        vint64m1_t vret = __riscv_vmv_v_x_i64m1(0, vl);

        for (int k = 0; k < 19; ++k) {
            const vint64m1_t vr = __riscv_vrem_vx_i64m1(vx, 10, vl);
            vret = __riscv_vadd_vv_i64m1(vret, vr, vl);
            vx = __riscv_vdiv_vx_i64m1(vx, 10, vl);
        }

        const vfloat64m1_t vfy = __riscv_vfcvt_f_x_v_f64m1(vy, vl);
        const vfloat64m1_t vfr = __riscv_vfcvt_f_x_v_f64m1(vret, vl);
        const vfloat64m1_t vout = __riscv_vfdiv_vv_f64m1(vfy, vfr, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);

        i += vl;
    }
}
