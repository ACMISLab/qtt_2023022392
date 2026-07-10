/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3423
 * Dataset record id: teacher::codenet_81fa4420cf4cf20c_variant_b::grounded_direct_v1
 * sample_id: codenet_81fa4420cf4cf20c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void gap_block_neighbor_smooth(const float *input, float *output, int rows, int cols, const unsigned int *gaps, int gap_len)
{
    int r, c, gi;

    if (!input || !output || !gaps || rows <= 0 || cols <= 0 || gap_len <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        const float *src_row = input + r * cols;
        float *dst_row = output + r * cols;
        for (c = 0; c < cols; ++c) {
            dst_row[c] = src_row[c];
        }
    }

    for (gi = 0; gi < gap_len; ++gi) {
        int g = (int)gaps[gi];
        if (g <= 0 || g * 2 >= rows || g * 2 >= cols) {
            continue;
        }

        for (int rb = g; rb < rows - g; rb += 16) {
            int r_end = rb + 16;
            if (r_end > rows - g) {
                r_end = rows - g;
            }

            for (int cb = g; cb < cols - g; cb += 16) {
                int c_end = cb + 16;
                if (c_end > cols - g) {
                    c_end = cols - g;
                }

                for (r = rb; r < r_end; ++r) {
                    float *row = output + r * cols;
                    float *row_up = row - g * cols;
                    float *row_dn = row + g * cols;

                    for (c = cb; c < c_end; ++c) {
                        float axial = row_up[c] + row_dn[c] + row[c - g] + row[c + g];
                        float diag = row_up[c - g] + row_up[c + g] + row_dn[c - g] + row_dn[c + g];
                        row[c] = 0.45f * row[c] + 0.10f * axial + 0.0375f * diag;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void gap_block_neighbor_smooth(const float *input, float *output, int rows, int cols, const unsigned int *gaps, int gap_len)
{
    if (!input || !output || !gaps || rows <= 0 || cols <= 0 || gap_len <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const float *src_row = input + (ptrdiff_t)r * (ptrdiff_t)cols;
        float *dst_row = output + (ptrdiff_t)r * (ptrdiff_t)cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src_row + c, vl);
            __riscv_vse32_v_f32m1(dst_row + c, v, vl);
            c += (int)vl;
        }
    }

    for (int gi = 0; gi < gap_len; ++gi) {
        int g = (int)gaps[gi];
        if (g <= 0 || g * 2 >= rows || g * 2 >= cols) {
            continue;
        }

        for (int rb = g; rb < rows - g; rb += 16) {
            int r_end = rb + 16;
            if (r_end > rows - g) {
                r_end = rows - g;
            }

            for (int cb = g; cb < cols - g; cb += 16) {
                int c_end = cb + 16;
                if (c_end > cols - g) {
                    c_end = cols - g;
                }

                for (int r = rb; r < r_end; ++r) {
                    float *row = output + (ptrdiff_t)r * (ptrdiff_t)cols;
                    float *row_up = row - (ptrdiff_t)g * (ptrdiff_t)cols;
                    float *row_dn = row + (ptrdiff_t)g * (ptrdiff_t)cols;

                    if (g >= 4) {
                        int c = cb;
                        while (c < c_end) {
                            int rem = c_end - c;
                            size_t chunk = (size_t)g;
                            if (chunk > (size_t)rem) {
                                chunk = (size_t)rem;
                            }
                            size_t vl = __riscv_vsetvl_e32m1(chunk);

                            vfloat32m1_t v_row = __riscv_vle32_v_f32m1(row + c, vl);
                            vfloat32m1_t v_up = __riscv_vle32_v_f32m1(row_up + c, vl);
                            vfloat32m1_t v_dn = __riscv_vle32_v_f32m1(row_dn + c, vl);

                            vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row + c - g, vl);
                            vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row + c + g, vl);

                            vfloat32m1_t v_up_l = __riscv_vle32_v_f32m1(row_up + c - g, vl);
                            vfloat32m1_t v_up_r = __riscv_vle32_v_f32m1(row_up + c + g, vl);
                            vfloat32m1_t v_dn_l = __riscv_vle32_v_f32m1(row_dn + c - g, vl);
                            vfloat32m1_t v_dn_r = __riscv_vle32_v_f32m1(row_dn + c + g, vl);

                            vfloat32m1_t v_ax = __riscv_vfadd_vv_f32m1(v_up, v_dn, vl);
                            v_ax = __riscv_vfadd_vv_f32m1(v_ax, v_left, vl);
                            v_ax = __riscv_vfadd_vv_f32m1(v_ax, v_right, vl);

                            vfloat32m1_t v_dg = __riscv_vfadd_vv_f32m1(v_up_l, v_up_r, vl);
                            v_dg = __riscv_vfadd_vv_f32m1(v_dg, v_dn_l, vl);
                            v_dg = __riscv_vfadd_vv_f32m1(v_dg, v_dn_r, vl);

                            vfloat32m1_t v_out = __riscv_vfmul_vf_f32m1(v_row, 0.45f, vl);
                            vfloat32m1_t v_tmp = __riscv_vfmul_vf_f32m1(v_ax, 0.10f, vl);
                            v_out = __riscv_vfadd_vv_f32m1(v_out, v_tmp, vl);
                            v_tmp = __riscv_vfmul_vf_f32m1(v_dg, 0.0375f, vl);
                            v_out = __riscv_vfadd_vv_f32m1(v_out, v_tmp, vl);

                            __riscv_vse32_v_f32m1(row + c, v_out, vl);
                            c += (int)vl;
                        }
                    } else {
                        for (int c = cb; c < c_end; ++c) {
                            float axial = row_up[c] + row_dn[c] + row[c - g] + row[c + g];
                            float diag = row_up[c - g] + row_up[c + g] + row_dn[c - g] + row_dn[c + g];
                            row[c] = 0.45f * row[c] + 0.10f * axial + 0.0375f * diag;
                        }
                    }
                }
            }
        }
    }
}
