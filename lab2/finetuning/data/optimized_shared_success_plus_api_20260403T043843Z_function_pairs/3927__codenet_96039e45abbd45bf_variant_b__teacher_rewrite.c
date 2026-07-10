/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3927
 * Dataset record id: teacher::codenet_96039e45abbd45bf_variant_b::grounded_direct_v1
 * sample_id: codenet_96039e45abbd45bf_variant_b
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
void build_stride_block_score(const int *base, int rows, int cols, int *score) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int row_off = i * cols;
        for (int j = 0; j < cols; ++j) {
            score[row_off + j] = 0;
        }
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int step = base[i * cols + j];
            if (step < 2) {
                continue;
            }

            for (int r = i; r < rows; r += step) {
                int r_end = r + step;
                if (r_end > rows) {
                    r_end = rows;
                }

                for (int c = j; c < cols; c += step) {
                    int c_end = c + step;
                    if (c_end > cols) {
                        c_end = cols;
                    }

                    for (int rr = r; rr < r_end; ++rr) {
                        int rr_off = rr * cols;
                        for (int cc = c; cc < c_end; ++cc) {
                            score[rr_off + cc] += 1;
                        }
                    }
                }
            }
        }
    }

    if (rows > 2 && cols > 2) {
        for (int i = 1; i < rows - 1; ++i) {
            for (int j = 1; j < cols - 1; ++j) {
                int idx = i * cols + j;
                int neighbor_sum = score[idx] + score[idx - cols] + score[idx + cols] + score[idx - 1] + score[idx + 1];
                score[idx] = neighbor_sum / 5;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_stride_block_score(const int *base, int rows, int cols, int *score) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int *dst = score + (i * cols);
        int remaining = cols;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)dst, vz, vl);
            dst += (int)vl;
            remaining -= (int)vl;
        }
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int step = base[i * cols + j];
            if (step < 2) {
                continue;
            }

            for (int r = i; r < rows; r += step) {
                int r_end = r + step;
                if (r_end > rows) {
                    r_end = rows;
                }

                for (int c = j; c < cols; c += step) {
                    int c_end = c + step;
                    if (c_end > cols) {
                        c_end = cols;
                    }

                    for (int rr = r; rr < r_end; ++rr) {
                        int rr_off = rr * cols;
                        int *p = score + rr_off + c;
                        int cc_remaining = c_end - c;
                        while (cc_remaining > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)cc_remaining);
                            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)p, vl);
                            v = __riscv_vadd_vx_i32m1(v, 1, vl);
                            __riscv_vse32_v_i32m1((int32_t *)p, v, vl);
                            p += (int)vl;
                            cc_remaining -= (int)vl;
                        }
                    }
                }
            }
        }
    }

    if (rows > 2 && cols > 2) {
        for (int i = 1; i < rows - 1; ++i) {
            for (int j = 1; j < cols - 1; ++j) {
                int idx = i * cols + j;
                int neighbor_sum = score[idx] + score[idx - cols] + score[idx + cols] + score[idx - 1] + score[idx + 1];
                score[idx] = neighbor_sum / 5;
            }
        }
    }
}
