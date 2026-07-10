/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6798
 * Dataset record id: teacher::codenet_4ee3312809d55f25_variant_a::grounded_direct_v1
 * sample_id: codenet_4ee3312809d55f25_variant_a
 * split: val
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
double clipped_polygon_area_strided(const double *coords, int point_count, int stride, double cross_cap) {
    if (coords == 0 || point_count < 3 || stride < 2 || cross_cap < 0.0) {
        return 0.0;
    }

    double area2 = 0.0;
    int base = 0;
    for (int i = 0; i < point_count; ++i) {
        int next = (i + 1 == point_count) ? 0 : (i + 1);
        int next_base = next * stride;

        double cross = coords[base] * coords[next_base + 1]
                     - coords[next_base] * coords[base + 1];

        if (cross > cross_cap) {
            cross = cross_cap;
        } else if (cross < -cross_cap) {
            cross = -cross_cap;
        }

        area2 += cross;
        base += stride;
    }

    if (area2 < 0.0) {
        area2 = -area2;
    }
    return 0.5 * area2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double clipped_polygon_area_strided(const double *coords, int point_count, int stride, double cross_cap)
{
    if (coords == 0 || point_count < 3 || stride < 2 || cross_cap < 0.0) {
        return 0.0;
    }

    double area2 = 0.0;
    int pair_count = point_count - 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);

    if (pair_count > 0) {
        const size_t vlmax = __riscv_vsetvlmax_e64m1();
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int i = 0;
        while (i < pair_count) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(pair_count - i));
            const double *base = coords + (ptrdiff_t)i * (ptrdiff_t)stride;

            vfloat64m1_t x0 = __riscv_vlse64_v_f64m1(base, byte_stride, vl);
            vfloat64m1_t y0 = __riscv_vlse64_v_f64m1(base + 1, byte_stride, vl);
            vfloat64m1_t x1 = __riscv_vlse64_v_f64m1(base + stride, byte_stride, vl);
            vfloat64m1_t y1 = __riscv_vlse64_v_f64m1(base + stride + 1, byte_stride, vl);

            vfloat64m1_t p0 = __riscv_vfmul_vv_f64m1(x0, y1, vl);
            vfloat64m1_t p1 = __riscv_vfmul_vv_f64m1(x1, y0, vl);
            vfloat64m1_t cross = __riscv_vfsub_vv_f64m1(p0, p1, vl);

            cross = __riscv_vfmin_vf_f64m1(cross, cross_cap, vl);
            cross = __riscv_vfmax_vf_f64m1(cross, -cross_cap, vl);

            vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, cross, vl);
            i += (int)vl;
        }

        vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vinit, vlmax);
        area2 += __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    {
        int base = (point_count - 1) * stride;
        double cross = coords[base] * coords[1] - coords[0] * coords[base + 1];
        if (cross > cross_cap) {
            cross = cross_cap;
        } else if (cross < -cross_cap) {
            cross = -cross_cap;
        }
        area2 += cross;
    }

    if (area2 < 0.0) {
        area2 = -area2;
    }
    return 0.5 * area2;
}
