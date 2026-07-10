/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5235
 * Dataset record id: teacher::codenet_cf3bf3d2a0fcb73e_variant_b::grounded_direct_v1
 * sample_id: codenet_cf3bf3d2a0fcb73e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
void block_contrast_map(const int *input, int *output, int rows, int cols)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r + 1 < rows; r += 2) {
        const int *row0 = input + r * cols;
        const int *row1 = row0 + cols;
        int *out0 = output + r * cols;
        int *out1 = out0 + cols;

        for (int c = 0; c + 1 < cols; c += 2) {
            int v[4];
            v[0] = row0[c];
            v[1] = row0[c + 1];
            v[2] = row1[c];
            v[3] = row1[c + 1];

            for (int i = 0; i < 3; ++i) {
                for (int n = 0; n < 3 - i; ++n) {
                    if (v[n] < v[n + 1]) {
                        int t = v[n];
                        v[n] = v[n + 1];
                        v[n + 1] = t;
                    }
                }
            }

            int score = (v[0] + v[1]) - (v[2] + v[3]);
            out0[c] = score;
            out0[c + 1] = score;
            out1[c] = score;
            out1[c + 1] = score;
        }
    }

    if (rows & 1) {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            output[r * cols + c] = input[r * cols + c];
        }
    }

    if (cols & 1) {
        int c = cols - 1;
        for (int r = 0; r < rows; ++r) {
            output[r * cols + c] = input[r * cols + c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_contrast_map(const int *input, int *output, int rows, int cols)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    int even_rows = rows & ~1;
    int even_cols = cols & ~1;
    ptrdiff_t col_stride = (ptrdiff_t)(2 * (int)sizeof(int));

    for (int r = 0; r < even_rows; r += 2) {
        const int *row0 = input + r * cols;
        const int *row1 = row0 + cols;
        int *out0 = output + r * cols;
        int *out1 = out0 + cols;

        int blocks = even_cols / 2;
        int b = 0;
        while (b < blocks) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(blocks - b));

            const int *base0 = row0 + (2 * b);
            const int *base1 = row1 + (2 * b);
            int *out_base0 = out0 + (2 * b);
            int *out_base1 = out1 + (2 * b);

            vint32m1_t va = __riscv_vlse32_v_i32m1(base0, col_stride, vl);
            vint32m1_t vb = __riscv_vlse32_v_i32m1(base0 + 1, col_stride, vl);
            vint32m1_t vc = __riscv_vlse32_v_i32m1(base1, col_stride, vl);
            vint32m1_t vd = __riscv_vlse32_v_i32m1(base1 + 1, col_stride, vl);

            vint32m1_t vab_hi = __riscv_vmax_vv_i32m1(va, vb, vl);
            vint32m1_t vab_lo = __riscv_vmin_vv_i32m1(va, vb, vl);
            vint32m1_t vcd_hi = __riscv_vmax_vv_i32m1(vc, vd, vl);
            vint32m1_t vcd_lo = __riscv_vmin_vv_i32m1(vc, vd, vl);

            vint32m1_t vmax1 = __riscv_vmax_vv_i32m1(vab_hi, vcd_hi, vl);
            vint32m1_t vmin1 = __riscv_vmin_vv_i32m1(vab_hi, vcd_hi, vl);
            vint32m1_t vmax2 = __riscv_vmax_vv_i32m1(vab_lo, vcd_lo, vl);
            vint32m1_t vmin2 = __riscv_vmin_vv_i32m1(vab_lo, vcd_lo, vl);

            vint32m1_t vmid_hi = __riscv_vmax_vv_i32m1(vmin1, vmax2, vl);
            vint32m1_t vmid_lo = __riscv_vmin_vv_i32m1(vmin1, vmax2, vl);

            vint32m1_t vtop2 = __riscv_vadd_vv_i32m1(vmax1, vmid_hi, vl);
            vint32m1_t vbot2 = __riscv_vadd_vv_i32m1(vmin2, vmid_lo, vl);
            vint32m1_t vscore = __riscv_vsub_vv_i32m1(vtop2, vbot2, vl);

            __riscv_vsse32_v_i32m1(out_base0, col_stride, vscore, vl);
            __riscv_vsse32_v_i32m1(out_base0 + 1, col_stride, vscore, vl);
            __riscv_vsse32_v_i32m1(out_base1, col_stride, vscore, vl);
            __riscv_vsse32_v_i32m1(out_base1 + 1, col_stride, vscore, vl);

            b += (int)vl;
        }
    }

    if (rows & 1) {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            output[r * cols + c] = input[r * cols + c];
        }
    }

    if (cols & 1) {
        int c = cols - 1;
        for (int r = 0; r < rows; ++r) {
            output[r * cols + c] = input[r * cols + c];
        }
    }
}
