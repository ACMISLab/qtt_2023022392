/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6404
 * Dataset record id: teacher::codenet_b745f3ba22269f33_simple_seed::skeleton_first_v1
 * sample_id: codenet_b745f3ba22269f33_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void simple_seed(const double *a, double *b, int N, double x, double y) {
    double q = 0.0;
    for (int i = 0; i < N; ++i) {
        double a0 = a[3 * i + 0];
        double a1 = a[3 * i + 1];
        double a2 = a[3 * i + 2];
        double dx = a0 - x;
        double dy = a1 - y;
        dx = dx < 0.0 ? -dx : dx;
        dy = dy < 0.0 ? -dy : dy;
        double bi = a2 + dx + dy;
        b[i] = bi;
        if (a2 > 0.0) {
            q = bi;
        }
    }
    for (int p = 0; p < N; ++p) {
        if (a[3 * p + 2] == 0.0) {
            b[p] = q;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const double *a, double *b, int N, double x, double y)
{
    if (N <= 0) return;

    const ptrdiff_t stride = (ptrdiff_t)3 * (ptrdiff_t)sizeof(double);

    for (int i = 0; i < N; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(N - i));
        const double *base = a + (ptrdiff_t)3 * (ptrdiff_t)i;

        vfloat64m1_t va0 = __riscv_vlse64_v_f64m1(base + 0, stride, vl);
        vfloat64m1_t va1 = __riscv_vlse64_v_f64m1(base + 1, stride, vl);
        vfloat64m1_t va2 = __riscv_vlse64_v_f64m1(base + 2, stride, vl);

        vfloat64m1_t vdx = __riscv_vfabs_v_f64m1(__riscv_vfsub_vf_f64m1(va0, x, vl), vl);
        vfloat64m1_t vdy = __riscv_vfabs_v_f64m1(__riscv_vfsub_vf_f64m1(va1, y, vl), vl);

        vfloat64m1_t vbi = __riscv_vfadd_vv_f64m1(va2, __riscv_vfadd_vv_f64m1(vdx, vdy, vl), vl);
        __riscv_vse64_v_f64m1(b + i, vbi, vl);

        i += (int)vl;
    }

    double q = 0.0;
    for (int p = N - 1; p >= 0; --p) {
        if (a[3 * p + 2] > 0.0) {
            q = b[p];
            break;
        }
    }

    for (int p = 0; p < N; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(N - p));

        const double *base = a + (ptrdiff_t)3 * (ptrdiff_t)p;
        vfloat64m1_t va2 = __riscv_vlse64_v_f64m1(base + 2, stride, vl);
        vbool64_t mz = __riscv_vmfeq_vf_f64m1_b64(va2, 0.0, vl);

        vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + p, vl);
        vfloat64m1_t vq = __riscv_vfmv_v_f_f64m1(q, vl);
        vfloat64m1_t vout = __riscv_vmerge_vvm_f64m1(vb, vq, mz, vl);
        __riscv_vse64_v_f64m1(b + p, vout, vl);

        p += (int)vl;
    }
}
