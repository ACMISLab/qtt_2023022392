/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6934
 * Dataset record id: teacher::codenet_85d3c270dfe1d0f3_variant_b::grounded_direct_v1
 * sample_id: codenet_85d3c270dfe1d0f3_variant_b
 * split: val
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
int score_monotonic_neighborhood_blocks(const int *matrix, int rows, int cols,
                                        int block_h, int block_w, int *scores) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int valid_blocks = 0;
    int block_index = 0;

    for (int br = 0; br + block_h <= rows; br += block_h) {
        for (int bc = 0; bc + block_w <= cols; bc += block_w) {
            int split = block_w / 2;
            int ordered = 1;
            int block_score = 0;

            for (int r = 0; r < block_h && ordered; ++r) {
                int row_base = (br + r) * cols + bc;

                for (int c = 0; c + 1 < split; ++c) {
                    if (matrix[row_base + c] > matrix[row_base + c + 1]) {
                        ordered = 0;
                        break;
                    }
                }

                for (int c = split; c + 1 < block_w; ++c) {
                    if (matrix[row_base + c] > matrix[row_base + c + 1]) {
                        ordered = 0;
                        break;
                    }
                }
            }

            if (ordered) {
                for (int r = 1; r < block_h - 1; ++r) {
                    for (int c = 1; c < block_w - 1; ++c) {
                        int idx = (br + r) * cols + (bc + c);
                        int lap = matrix[idx - cols] + matrix[idx + cols]
                                + matrix[idx - 1] + matrix[idx + 1]
                                - 4 * matrix[idx];
                        if (lap < 0) {
                            lap = -lap;
                        }
                        block_score += lap;
                    }
                }
                valid_blocks++;
            } else {
                block_score = -1;
            }

            if (scores != 0) {
                scores[block_index] = block_score;
            }
            block_index++;
        }
    }

    return valid_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>

int score_monotonic_neighborhood_blocks(const int *matrix, int rows, int cols,
                                        int block_h, int block_w, int *scores) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int valid_blocks = 0;
    int block_index = 0;

    for (int br = 0; br + block_h <= rows; br += block_h) {
        for (int bc = 0; bc + block_w <= cols; bc += block_w) {
            int split = block_w / 2;
            int ordered = 1;
            int block_score = 0;

            for (int r = 0; r < block_h && ordered; ++r) {
                int row_base = (br + r) * cols + bc;

                for (int c = 0; c + 1 < split; ++c) {
                    if (matrix[row_base + c] > matrix[row_base + c + 1]) {
                        ordered = 0;
                        break;
                    }
                }

                for (int c = split; c + 1 < block_w; ++c) {
                    if (matrix[row_base + c] > matrix[row_base + c + 1]) {
                        ordered = 0;
                        break;
                    }
                }
            }

            if (ordered) {
                if (block_h > 2 && block_w > 2) {
                    int inner_w = block_w - 2;
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_w);
                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                    for (int r = 1; r < block_h - 1; ++r) {
                        const int *row0 = matrix + (br + r) * cols + bc;
                        const int *rowm1 = row0 - cols;
                        const int *rowp1 = row0 + cols;

                        int c = 1;
                        while (c < block_w - 1) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)((block_w - 1) - c));

                            vint32m1_t vup = __riscv_vle32_v_i32m1(rowm1 + c, vl);
                            vint32m1_t vdown = __riscv_vle32_v_i32m1(rowp1 + c, vl);
                            vint32m1_t vleft = __riscv_vle32_v_i32m1(row0 + (c - 1), vl);
                            vint32m1_t vright = __riscv_vle32_v_i32m1(row0 + (c + 1), vl);
                            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row0 + c, vl);

                            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vup, vdown, vl);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                            vint32m1_t v4c = __riscv_vmul_vx_i32m1(vcenter, 4, vl);
                            vint32m1_t vlap = __riscv_vsub_vv_i32m1(vsum, v4c, vl);
                            vint32m1_t vneg = __riscv_vneg_v_i32m1(vlap, vl);
                            vint32m1_t vabs = __riscv_vmax_vv_i32m1(vlap, vneg, vl);

                            vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);
                            c += (int)vl;
                        }
                    }

                    __riscv_vsetvl_e32m1(vlmax);
                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
                    block_score = __riscv_vmv_x_s_i32m1_i32(red);
                }
                valid_blocks++;
            } else {
                block_score = -1;
            }

            if (scores != 0) {
                scores[block_index] = block_score;
            }
            block_index++;
        }
    }

    return valid_blocks;
}
