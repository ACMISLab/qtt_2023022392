/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1216
 * Dataset record id: teacher::codenet_2b28aa8b2e9282fe_variant_b::grounded_direct_v1
 * sample_id: codenet_2b28aa8b2e9282fe_variant_b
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
int matrix_stride_neighbor_filter(int rows, int cols, const int src[rows][cols], int threshold, int dst[rows][cols]) {
    int kept = 0;
    int r, c;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            dst[r][c] = (src[r][c] > 1) ? 1 : 0;
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) c_end = cols;

            int block_sum = 0;
            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    block_sum += src[r][c];
                }
            }

            if (block_sum <= threshold) {
                continue;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    if (src[r][c] <= 1) {
                        dst[r][c] = 0;
                        continue;
                    }

                    int step_r = r + 1;
                    int step_c = c + 1;
                    for (int rr = r + step_r, cc = c + step_c; rr < rows && cc < cols; rr += step_r, cc += step_c) {
                        dst[rr][cc] = 0;
                    }
                }
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            if (r == 0 || c == 0 || r + 1 == rows || c + 1 == cols) {
                dst[r][c] = 0;
                continue;
            }

            int neigh = src[r - 1][c] + src[r + 1][c] + src[r][c - 1] + src[r][c + 1];
            if (dst[r][c] != 0 && neigh >= threshold) {
                dst[r][c] = neigh;
                ++kept;
            } else {
                dst[r][c] = 0;
            }
        }
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_stride_neighbor_filter(int rows, int cols, const int src[rows][cols], int threshold,
                                  int dst[rows][cols])
{
    int kept = 0;
    int r, c;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        int cc = 0;
        while (cc < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - cc));
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)&src[r][cc], vl);
            vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vsrc, 1, vl);
            vint32m1_t vdst = __riscv_vmv_v_x_i32m1(0, vl);
            vdst = __riscv_vadd_vx_i32m1_m(m_gt1, vdst, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][cc], vdst, vl);
            cc += (int)vl;
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            int block_sum = 0;
            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    block_sum += src[r][c];
                }
            }

            if (block_sum <= threshold) {
                continue;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    if (src[r][c] <= 1) {
                        dst[r][c] = 0;
                        continue;
                    }

                    int step_r = r + 1;
                    int step_c = c + 1;
                    for (int rr = r + step_r, cc = c + step_c; rr < rows && cc < cols; rr += step_r, cc += step_c) {
                        dst[rr][cc] = 0;
                    }
                }
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            if (r == 0 || c == 0 || r + 1 == rows || c + 1 == cols) {
                dst[r][c] = 0;
                continue;
            }

            int neigh = src[r - 1][c] + src[r + 1][c] + src[r][c - 1] + src[r][c + 1];
            if (dst[r][c] != 0 && neigh >= threshold) {
                dst[r][c] = neigh;
                ++kept;
            } else {
                dst[r][c] = 0;
            }
        }
    }

    return kept;
}
