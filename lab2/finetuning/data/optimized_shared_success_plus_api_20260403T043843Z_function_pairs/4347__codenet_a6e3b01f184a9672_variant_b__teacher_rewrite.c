/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4347
 * Dataset record id: teacher::codenet_a6e3b01f184a9672_variant_b::grounded_direct_v1
 * sample_id: codenet_a6e3b01f184a9672_variant_b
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
void tiled_neighbor_accumulate(const float *input, int rows, int cols, int tile, float threshold, float *output) {
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 16;
    }

    for (int i = 0; i < rows * cols; ++i) {
        output[i] = 0.0f;
    }

    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    if (input[idx] >= threshold) {
                        float sum = 0.0f;
                        int nr0 = (r > 0) ? (r - 1) : r;
                        int nr1 = (r + 1 < rows) ? (r + 1) : r;
                        int nc0 = (c > 0) ? (c - 1) : c;
                        int nc1 = (c + 1 < cols) ? (c + 1) : c;

                        for (int nr = nr0; nr <= nr1; ++nr) {
                            int base = nr * cols;
                            for (int nc = nc0; nc <= nc1; ++nc) {
                                if (nr != r || nc != c) {
                                    sum += input[base + nc];
                                }
                            }
                        }

                        output[idx] = sum;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighbor_accumulate(const float *input, int rows, int cols, int tile, float threshold, float *output)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 16;
    }
    (void)tile;

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        output[i] = 0.0f;
    }

    if (rows >= 3 && cols >= 3) {
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            int row_above = (r - 1) * cols;
            int row_cur = r * cols;
            int row_below = (r + 1) * cols;

            while (c < cols - 1) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - 1 - c));

                vfloat32m1_t ul = __riscv_vle32_v_f32m1(input + row_above + (c - 1), vl);
                vfloat32m1_t uc = __riscv_vle32_v_f32m1(input + row_above + c, vl);
                vfloat32m1_t ur = __riscv_vle32_v_f32m1(input + row_above + (c + 1), vl);
                vfloat32m1_t ml = __riscv_vle32_v_f32m1(input + row_cur + (c - 1), vl);
                vfloat32m1_t mc = __riscv_vle32_v_f32m1(input + row_cur + c, vl);
                vfloat32m1_t mr = __riscv_vle32_v_f32m1(input + row_cur + (c + 1), vl);
                vfloat32m1_t dl = __riscv_vle32_v_f32m1(input + row_below + (c - 1), vl);
                vfloat32m1_t dc = __riscv_vle32_v_f32m1(input + row_below + c, vl);
                vfloat32m1_t dr = __riscv_vle32_v_f32m1(input + row_below + (c + 1), vl);

                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(ul, uc, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, ur, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, ml, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, mr, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, dl, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, dc, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, dr, vl);

                vbool32_t m = __riscv_vmfge_vf_f32m1_b32(mc, threshold, vl);
                __riscv_vse32_v_f32m1_m(m, output + row_cur + c, sum, vl);

                c += (int)vl;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }

            int idx = r * cols + c;
            if (input[idx] >= threshold) {
                float sum = 0.0f;
                int nr0 = (r > 0) ? (r - 1) : r;
                int nr1 = (r + 1 < rows) ? (r + 1) : r;
                int nc0 = (c > 0) ? (c - 1) : c;
                int nc1 = (c + 1 < cols) ? (c + 1) : c;

                for (int nr = nr0; nr <= nr1; ++nr) {
                    int base = nr * cols;
                    for (int nc = nc0; nc <= nc1; ++nc) {
                        if (nr != r || nc != c) {
                            sum += input[base + nc];
                        }
                    }
                }

                output[idx] = sum;
            }
        }
    }
}
