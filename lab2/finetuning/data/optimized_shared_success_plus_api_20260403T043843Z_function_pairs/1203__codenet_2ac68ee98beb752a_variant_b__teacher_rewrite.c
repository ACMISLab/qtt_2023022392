/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1203
 * Dataset record id: teacher::codenet_2ac68ee98beb752a_variant_b::grounded_direct_v1
 * sample_id: codenet_2ac68ee98beb752a_variant_b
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
int build_stride_mask(int rows, int cols,
                      const int src[rows][cols],
                      unsigned char mask[rows][cols],
                      int anchors[][2],
                      int max_anchors)
{
    int found = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r][c] = 0;
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 1; c < cols; ++c) {
            if (src[r][c] != 0 && mask[r][c] == 0) {
                if (found < max_anchors) {
                    anchors[found][0] = r;
                    anchors[found][1] = c;
                }
                ++found;

                for (int rr = r + r; rr < rows; rr += r) {
                    for (int cc = c + c; cc < cols; cc += c) {
                        int neighborhood_sum = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int nr = rr + dr;
                            if (nr < 0 || nr >= rows) {
                                continue;
                            }
                            for (int dc = -1; dc <= 1; ++dc) {
                                int nc = cc + dc;
                                if (nc < 0 || nc >= cols) {
                                    continue;
                                }
                                neighborhood_sum += src[nr][nc];
                            }
                        }
                        if (neighborhood_sum > 0) {
                            mask[rr][cc] = 1;
                        }
                    }
                }
            }
        }
    }

    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_mask(int rows, int cols, const int src[rows][cols], unsigned char mask[rows][cols], int anchors[][2], int max_anchors)
{
    int found = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r][c] = 0;
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 1; c < cols; ++c) {
            if (src[r][c] != 0 && mask[r][c] == 0) {
                if (found < max_anchors) {
                    anchors[found][0] = r;
                    anchors[found][1] = c;
                }
                ++found;

                for (int rr = r + r; rr < rows; rr += r) {
                    for (int cc = c + c; cc < cols; cc += c) {
                        int neighborhood_sum = 0;

                        if (cc > 0 && cc + 1 < cols) {
                            size_t vl3 = __riscv_vsetvl_e32m1(3);
                            if (vl3 == 3) {
                                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl3);
                                for (int dr = -1; dr <= 1; ++dr) {
                                    int nr = rr + dr;
                                    if ((unsigned)nr >= (unsigned)rows) {
                                        continue;
                                    }

                                    const int *row = src[nr] + (cc - 1);
                                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row, vl3);
                                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl3);
                                }

                                vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl3);
                                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, z, vl3);
                                int partial = 0;
                                __riscv_vse32_v_i32m1(&partial, red, 1);
                                neighborhood_sum = partial;
                            } else {
                                for (int dr = -1; dr <= 1; ++dr) {
                                    int nr = rr + dr;
                                    if ((unsigned)nr >= (unsigned)rows) {
                                        continue;
                                    }
                                    neighborhood_sum += src[nr][cc - 1];
                                    neighborhood_sum += src[nr][cc];
                                    neighborhood_sum += src[nr][cc + 1];
                                }
                            }
                        } else {
                            for (int dr = -1; dr <= 1; ++dr) {
                                int nr = rr + dr;
                                if (nr < 0 || nr >= rows) {
                                    continue;
                                }
                                for (int dc = -1; dc <= 1; ++dc) {
                                    int nc = cc + dc;
                                    if (nc < 0 || nc >= cols) {
                                        continue;
                                    }
                                    neighborhood_sum += src[nr][nc];
                                }
                            }
                        }

                        if (neighborhood_sum > 0) {
                            mask[rr][cc] = 1;
                        }
                    }
                }
            }
        }
    }

    return found;
}
