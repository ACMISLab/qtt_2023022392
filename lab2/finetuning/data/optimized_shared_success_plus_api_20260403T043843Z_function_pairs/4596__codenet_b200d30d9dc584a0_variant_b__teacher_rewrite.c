/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4596
 * Dataset record id: teacher::codenet_b200d30d9dc584a0_variant_b::grounded_direct_v1
 * sample_id: codenet_b200d30d9dc584a0_variant_b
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
void compute_composite_neighbor_map(const int *matrix, int rows, int cols, int max_value, unsigned char *prime_flags, int *neighbor_composite_count) {
    if (matrix == 0 || prime_flags == 0 || neighbor_composite_count == 0 || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        prime_flags[i] = 1;
    }
    prime_flags[0] = 0;
    if (max_value >= 1) {
        prime_flags[1] = 0;
    }

    for (int p = 2; p <= max_value / p; ++p) {
        if (prime_flags[p]) {
            for (int k = p * p; k <= max_value; k += p) {
                prime_flags[k] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int acc = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            int v = matrix[nr * cols + nc];
                            if (v >= 0 && v <= max_value && prime_flags[v] == 0) {
                                ++acc;
                            }
                        }
                    }
                    neighbor_composite_count[r * cols + c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_composite_neighbor_map(const int *matrix, int rows, int cols, int max_value, unsigned char *prime_flags, int *neighbor_composite_count)
{
    if (matrix == 0 || prime_flags == 0 || neighbor_composite_count == 0 || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        prime_flags[i] = 1;
    }
    prime_flags[0] = 0;
    if (max_value >= 1) {
        prime_flags[1] = 0;
    }

    for (int p = 2; p <= max_value / p; ++p) {
        if (prime_flags[p]) {
            for (int k = p * p; k <= max_value; k += p) {
                prime_flags[k] = 0;
            }
        }
    }

    int composite_mask[rows][cols];
    for (int r = 0; r < rows; ++r) {
        const int *src = matrix + r * cols;
        int *dst = composite_mask[r];
        for (int c = 0; c < cols; ++c) {
            int v = src[c];
            dst[c] = (v >= 0 && v <= max_value && prime_flags[v] == 0) ? 1 : 0;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        acc += composite_mask[nr][nc];
                    }
                }
                neighbor_composite_count[r * cols + c] = acc;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int acc_top = 0;
        int acc_bottom = 0;
        for (int dr = 0; dr <= 1; ++dr) {
            int nr = dr;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc >= 0 && nc < cols) {
                    acc_top += composite_mask[nr][nc];
                }
            }
        }
        for (int dr = -1; dr <= 0; ++dr) {
            int nr = (rows - 1) + dr;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc >= 0 && nc < cols) {
                    acc_bottom += composite_mask[nr][nc];
                }
            }
        }
        neighbor_composite_count[c] = acc_top;
        neighbor_composite_count[(rows - 1) * cols + c] = acc_bottom;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int acc_left = 0;
        int acc_right = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = r + dr;
            for (int dc = 0; dc <= 1; ++dc) {
                acc_left += composite_mask[nr][dc];
            }
            for (int dc = -1; dc <= 0; ++dc) {
                acc_right += composite_mask[nr][(cols - 1) + dc];
            }
        }
        neighbor_composite_count[r * cols] = acc_left;
        neighbor_composite_count[r * cols + (cols - 1)] = acc_right;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1 = composite_mask[r - 1];
        const int *row_0 = composite_mask[r];
        const int *row_p1 = composite_mask[r + 1];
        int *out_row = neighbor_composite_count + r * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)((cols - 1) - c));

            vint32m4_t a0 = __riscv_vle32_v_i32m4(row_m1 + (c - 1), vl);
            vint32m4_t a1 = __riscv_vle32_v_i32m4(row_m1 + c, vl);
            vint32m4_t a2 = __riscv_vle32_v_i32m4(row_m1 + (c + 1), vl);

            vint32m4_t b0 = __riscv_vle32_v_i32m4(row_0 + (c - 1), vl);
            vint32m4_t b1 = __riscv_vle32_v_i32m4(row_0 + c, vl);
            vint32m4_t b2 = __riscv_vle32_v_i32m4(row_0 + (c + 1), vl);

            vint32m4_t d0 = __riscv_vle32_v_i32m4(row_p1 + (c - 1), vl);
            vint32m4_t d1 = __riscv_vle32_v_i32m4(row_p1 + c, vl);
            vint32m4_t d2 = __riscv_vle32_v_i32m4(row_p1 + (c + 1), vl);

            vint32m4_t s = __riscv_vadd_vv_i32m4(a0, a1, vl);
            s = __riscv_vadd_vv_i32m4(s, a2, vl);
            s = __riscv_vadd_vv_i32m4(s, b0, vl);
            s = __riscv_vadd_vv_i32m4(s, b1, vl);
            s = __riscv_vadd_vv_i32m4(s, b2, vl);
            s = __riscv_vadd_vv_i32m4(s, d0, vl);
            s = __riscv_vadd_vv_i32m4(s, d1, vl);
            s = __riscv_vadd_vv_i32m4(s, d2, vl);

            __riscv_vse32_v_i32m4(out_row + c, s, vl);
            c += (int)vl;
        }
    }
}
