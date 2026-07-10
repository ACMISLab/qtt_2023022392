/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4214
 * Dataset record id: teacher::codenet_a1acd658b59e02ba_variant_a::grounded_direct_v1
 * sample_id: codenet_a1acd658b59e02ba_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int point_in_convex_interleaved(const double *xy, int n, double px, double py, double tol, double *min_margin) {
    if (xy == 0 || min_margin == 0 || n < 3) {
        return 0;
    }

    double worst_cross = 1e300;
    int outside = 0;

    for (int i = 0; i < n; ++i) {
        int j = i + 1;
        if (j == n) {
            j = 0;
        }

        const double *a = xy + 2 * i;
        const double *b = xy + 2 * j;

        double ex = b[0] - a[0];
        double ey = b[1] - a[1];
        double qx = px - a[0];
        double qy = py - a[1];
        double cross = ex * qy - ey * qx;

        if (cross < worst_cross) {
            worst_cross = cross;
        }
        if (cross < -tol) {
            outside = 1;
        }
    }

    *min_margin = worst_cross;
    return outside ? 0 : 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int point_in_convex_interleaved(const double *xy, int n, double px, double py, double tol, double *min_margin)
{
    if (xy == 0 || min_margin == 0 || n < 3) {
        return 0;
    }

    const int edges = n - 1;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)edges);
    vfloat64m1_t vworst = __riscv_vfmv_v_f_f64m1(1e300, vlmax);
    const ptrdiff_t stride_bytes = (ptrdiff_t)2 * (ptrdiff_t)sizeof(double);

    int i = 0;
    while (i < edges) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(edges - i));

        const double *a = xy + (ptrdiff_t)2 * (ptrdiff_t)i;
        const double *b = a + 2;

        vfloat64m1_t vax = __riscv_vlse64_v_f64m1(a, stride_bytes, vl);
        vfloat64m1_t vay = __riscv_vlse64_v_f64m1(a + 1, stride_bytes, vl);
        vfloat64m1_t vbx = __riscv_vlse64_v_f64m1(b, stride_bytes, vl);
        vfloat64m1_t vby = __riscv_vlse64_v_f64m1(b + 1, stride_bytes, vl);

        vfloat64m1_t vex = __riscv_vfsub_vv_f64m1(vbx, vax, vl);
        vfloat64m1_t vey = __riscv_vfsub_vv_f64m1(vby, vay, vl);

        vfloat64m1_t vpx = __riscv_vfmv_v_f_f64m1(px, vl);
        vfloat64m1_t vpy = __riscv_vfmv_v_f_f64m1(py, vl);
        vfloat64m1_t vqx = __riscv_vfsub_vv_f64m1(vpx, vax, vl);
        vfloat64m1_t vqy = __riscv_vfsub_vv_f64m1(vpy, vay, vl);

        vfloat64m1_t vprod1 = __riscv_vfmul_vv_f64m1(vex, vqy, vl);
        vfloat64m1_t vprod2 = __riscv_vfmul_vv_f64m1(vey, vqx, vl);
        vfloat64m1_t vcross = __riscv_vfsub_vv_f64m1(vprod1, vprod2, vl);

        vworst = __riscv_vfmin_vv_f64m1_tu(vworst, vworst, vcross, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t vinf = __riscv_vfmv_v_f_f64m1(__builtin_huge_val(), vlmax);
    vfloat64m1_t vred = __riscv_vfredmin_vs_f64m1_f64m1(vworst, vinf, vlmax);
    double worst_cross = __riscv_vfmv_f_s_f64m1_f64(vred);

    {
        const double ax = xy[(ptrdiff_t)2 * (ptrdiff_t)(n - 1)];
        const double ay = xy[(ptrdiff_t)2 * (ptrdiff_t)(n - 1) + 1];
        const double bx = xy[0];
        const double by = xy[1];

        const double ex = bx - ax;
        const double ey = by - ay;
        const double qx = px - ax;
        const double qy = py - ay;
        const double cross = ex * qy - ey * qx;
        if (cross < worst_cross) {
            worst_cross = cross;
        }
    }

    *min_margin = worst_cross;
    return (worst_cross < -tol) ? 0 : 1;
}
