/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5500
 * Dataset record id: teacher::codenet_da846b3e3918fa01_variant_b::grounded_direct_v1
 * sample_id: codenet_da846b3e3918fa01_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void smooth3x3_block(const double *src, double *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            const double *srow = src + i * src_stride;
            double *drow = dst + i * dst_stride;
            for (int j = 0; j < cols; ++j) {
                drow[j] = srow[j];
            }
        }
        return;
    }

    for (int j = 0; j < cols; ++j) {
        dst[j] = src[j];
        dst[(rows - 1) * dst_stride + j] = src[(rows - 1) * src_stride + j];
    }

    for (int i = 1; i < rows - 1; ++i) {
        const double *r0 = src + (i - 1) * src_stride;
        const double *r1 = src + i * src_stride;
        const double *r2 = src + (i + 1) * src_stride;
        double *drow = dst + i * dst_stride;

        drow[0] = r1[0];

        int j = 1;
        for (; j + 1 < cols - 1; j += 2) {
            double s0 = r0[j - 1] + r0[j] + r0[j + 1]
                      + r1[j - 1] + r1[j] + r1[j + 1]
                      + r2[j - 1] + r2[j] + r2[j + 1];

            double s1 = r0[j] + r0[j + 1] + r0[j + 2]
                      + r1[j] + r1[j + 1] + r1[j + 2]
                      + r2[j] + r2[j + 1] + r2[j + 2];

            drow[j] = s0 * (1.0 / 9.0);
            drow[j + 1] = s1 * (1.0 / 9.0);
        }

        for (; j < cols - 1; ++j) {
            double s = r0[j - 1] + r0[j] + r0[j + 1]
                     + r1[j - 1] + r1[j] + r1[j + 1]
                     + r2[j - 1] + r2[j] + r2[j + 1];
            drow[j] = s * (1.0 / 9.0);
        }

        drow[cols - 1] = r1[cols - 1];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth3x3_block(const double *src, double *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            const double *srow = src + (ptrdiff_t)i * src_stride;
            double *drow = dst + (ptrdiff_t)i * dst_stride;
            for (int j = 0; j < cols; ++j) {
                drow[j] = srow[j];
            }
        }
        return;
    }

    {
        const double *srow0 = src;
        double *drow0 = dst;
        const double *srowN = src + (ptrdiff_t)(rows - 1) * src_stride;
        double *drowN = dst + (ptrdiff_t)(rows - 1) * dst_stride;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - j));
            vfloat64m1_t v0 = __riscv_vle64_v_f64m1(srow0 + j, vl);
            __riscv_vse64_v_f64m1(drow0 + j, v0, vl);
            vfloat64m1_t vN = __riscv_vle64_v_f64m1(srowN + j, vl);
            __riscv_vse64_v_f64m1(drowN + j, vN, vl);
            j += (int)vl;
        }
    }

    const double inv9 = 1.0 / 9.0;
    const int interior_end = cols - 1;

    for (int i = 1; i < rows - 1; ++i) {
        const double *r0 = src + (ptrdiff_t)(i - 1) * src_stride;
        const double *r1 = src + (ptrdiff_t)i * src_stride;
        const double *r2 = src + (ptrdiff_t)(i + 1) * src_stride;
        double *drow = dst + (ptrdiff_t)i * dst_stride;

        drow[0] = r1[0];

        int j = 1;
        while (j < interior_end) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(interior_end - j));

            vfloat64m1_t sum = __riscv_vle64_v_f64m1(r0 + j - 1, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, __riscv_vle64_v_f64m1(r0 + j, vl), vl);
            sum = __riscv_vfadd_vv_f64m1(sum, __riscv_vle64_v_f64m1(r0 + j + 1, vl), vl);
            sum = __riscv_vfadd_vv_f64m1(sum, __riscv_vle64_v_f64m1(r1 + j - 1, vl), vl);
            sum = __riscv_vfadd_vv_f64m1(sum, __riscv_vle64_v_f64m1(r1 + j, vl), vl);
            sum = __riscv_vfadd_vv_f64m1(sum, __riscv_vle64_v_f64m1(r1 + j + 1, vl), vl);
            sum = __riscv_vfadd_vv_f64m1(sum, __riscv_vle64_v_f64m1(r2 + j - 1, vl), vl);
            sum = __riscv_vfadd_vv_f64m1(sum, __riscv_vle64_v_f64m1(r2 + j, vl), vl);
            sum = __riscv_vfadd_vv_f64m1(sum, __riscv_vle64_v_f64m1(r2 + j + 1, vl), vl);

            vfloat64m1_t avg = __riscv_vfmul_vf_f64m1(sum, inv9, vl);
            __riscv_vse64_v_f64m1(drow + j, avg, vl);

            j += (int)vl;
        }

        drow[cols - 1] = r1[cols - 1];
    }
}
