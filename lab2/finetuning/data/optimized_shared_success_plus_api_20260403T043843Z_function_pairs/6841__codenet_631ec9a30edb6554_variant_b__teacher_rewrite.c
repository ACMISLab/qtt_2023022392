/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6841
 * Dataset record id: teacher::codenet_631ec9a30edb6554_variant_b::grounded_direct_v1
 * sample_id: codenet_631ec9a30edb6554_variant_b
 * split: val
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
void compute_block_dot2x2(const double *a, const double *b, int rows, int cols, int stride_a, int stride_b, double *out, int out_stride) {
    int block_rows = rows / 2;
    int block_cols = cols / 2;

    for (int br = 0; br < block_rows; ++br) {
        for (int bc = 0; bc < block_cols; ++bc) {
            double block_a[2][2];
            double block_b[2][2];
            int base_r = br * 2;
            int base_c = bc * 2;

            for (int i = 0; i < 2; ++i) {
                const double *row_a = a + (base_r + i) * stride_a + base_c;
                const double *row_b = b + (base_r + i) * stride_b + base_c;
                for (int j = 0; j < 2; ++j) {
                    block_a[i][j] = row_a[j];
                    block_b[i][j] = row_b[j];
                }
            }

            double dot = 0.0;
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    dot += block_a[i][j] * block_b[i][j];
                }
            }

            out[br * out_stride + bc] = dot;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_block_dot2x2(const double *a, const double *b, int rows, int cols, int stride_a, int stride_b, double *out, int out_stride)
{
    int block_rows = rows / 2;
    int block_cols = cols / 2;

    for (int br = 0; br < block_rows; ++br) {
        int base_r = br * 2;
        const double *a0 = a + (ptrdiff_t)base_r * (ptrdiff_t)stride_a;
        const double *a1 = a + (ptrdiff_t)(base_r + 1) * (ptrdiff_t)stride_a;
        const double *b0 = b + (ptrdiff_t)base_r * (ptrdiff_t)stride_b;
        const double *b1 = b + (ptrdiff_t)(base_r + 1) * (ptrdiff_t)stride_b;
        double *out_row = out + (ptrdiff_t)br * (ptrdiff_t)out_stride;

        const ptrdiff_t pair_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(double);
        for (int bc = 0; bc < block_cols; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(block_cols - bc));
            const double *pa0 = a0 + (ptrdiff_t)(2 * bc);
            const double *pb0 = b0 + (ptrdiff_t)(2 * bc);
            const double *pa1 = a1 + (ptrdiff_t)(2 * bc);
            const double *pb1 = b1 + (ptrdiff_t)(2 * bc);

            vfloat64m1_t va0_e = __riscv_vlse64_v_f64m1(pa0, pair_stride, vl);
            vfloat64m1_t va0_o = __riscv_vlse64_v_f64m1(pa0 + 1, pair_stride, vl);
            vfloat64m1_t vb0_e = __riscv_vlse64_v_f64m1(pb0, pair_stride, vl);
            vfloat64m1_t vb0_o = __riscv_vlse64_v_f64m1(pb0 + 1, pair_stride, vl);

            vfloat64m1_t va1_e = __riscv_vlse64_v_f64m1(pa1, pair_stride, vl);
            vfloat64m1_t va1_o = __riscv_vlse64_v_f64m1(pa1 + 1, pair_stride, vl);
            vfloat64m1_t vb1_e = __riscv_vlse64_v_f64m1(pb1, pair_stride, vl);
            vfloat64m1_t vb1_o = __riscv_vlse64_v_f64m1(pb1 + 1, pair_stride, vl);

            vfloat64m1_t vdot = __riscv_vfmul_vv_f64m1(va0_e, vb0_e, vl);
            vdot = __riscv_vfmacc_vv_f64m1(vdot, va0_o, vb0_o, vl);
            vdot = __riscv_vfmacc_vv_f64m1(vdot, va1_e, vb1_e, vl);
            vdot = __riscv_vfmacc_vv_f64m1(vdot, va1_o, vb1_o, vl);

            __riscv_vse64_v_f64m1(out_row + bc, vdot, vl);
            bc += (int)vl;
        }
    }
}
