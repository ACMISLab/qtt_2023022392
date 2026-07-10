/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1648
 * Dataset record id: teacher::codenet_3ab46c881857046b_variant_b::grounded_direct_v1
 * sample_id: codenet_3ab46c881857046b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void fuse_row_envelope_with_neighborhood(const int *grid, int rows, int cols, int *right_max_buf, int *out) {
    if (!grid || !right_max_buf || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        right_max_buf[base + cols - 1] = grid[base + cols - 1];
        for (int c = cols - 2; c >= 0; --c) {
            int next_right = right_max_buf[base + c + 1];
            int current = grid[base + c];
            right_max_buf[base + c] = (next_right > current) ? next_right : current;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int left_max = grid[base];
        for (int c = 0; c < cols; ++c) {
            int current = grid[base + c];
            if (current > left_max) {
                left_max = current;
            }

            int right_max = right_max_buf[base + c];
            int envelope = (left_max < right_max) ? left_max : right_max;

            int local_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int nbase = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    local_sum += grid[nbase + nc];
                }
            }

            out[base + c] = envelope + local_sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fuse_row_envelope_with_neighborhood(const int *grid, int rows, int cols, int *right_max_buf, int *out)
{
    if (!grid || !right_max_buf || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        right_max_buf[base + cols - 1] = grid[base + cols - 1];
        for (int c = cols - 2; c >= 0; --c) {
            int next_right = right_max_buf[base + c + 1];
            int current = grid[base + c];
            right_max_buf[base + c] = (next_right > current) ? next_right : current;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            int base = r * cols;
            int left_max = grid[base];
            for (int c = 0; c < cols; ++c) {
                int current = grid[base + c];
                if (current > left_max) {
                    left_max = current;
                }
                int right_max = right_max_buf[base + c];
                int envelope = (left_max < right_max) ? left_max : right_max;

                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) continue;
                    int nbase = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) continue;
                        local_sum += grid[nbase + nc];
                    }
                }
                out[base + c] = envelope + local_sum;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int left_max = grid[base];

        for (int c = 0; c < cols; ) {
            if (r > 0 && r + 1 < rows && c == 0) {
                int current = grid[base];
                if (current > left_max) left_max = current;
                int right_max = right_max_buf[base];
                int envelope = (left_max < right_max) ? left_max : right_max;

                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) continue;
                    int nbase = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = dc;
                        if (nc < 0 || nc >= cols) continue;
                        local_sum += grid[nbase + nc];
                    }
                }
                out[base] = envelope + local_sum;
                c = 1;
                continue;
            }

            if (r > 0 && r + 1 < rows && c > 0 && c + 1 < cols) {
                int last_interior = cols - 2;
                if (c > last_interior) {
                    break;
                }

                size_t avl = (size_t)((cols - 1) - c);
                size_t vl = __riscv_vsetvl_e32m1(avl);

                int env[vl];
                for (size_t i = 0; i < vl; ++i) {
                    int idx = base + c + (int)i;
                    int cur = grid[idx];
                    if (cur > left_max) {
                        left_max = cur;
                    }
                    int rm = right_max_buf[idx];
                    env[i] = (left_max < rm) ? left_max : rm;
                }

                const int32_t *rowm1 = (const int32_t *)(grid + (r - 1) * cols);
                const int32_t *row0  = (const int32_t *)(grid + r * cols);
                const int32_t *rowp1 = (const int32_t *)(grid + (r + 1) * cols);

                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t v00 = __riscv_vle32_v_i32m1(rowm1 + (c - 1), vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1(rowm1 + (c + 0), vl);
                vint32m1_t v02 = __riscv_vle32_v_i32m1(rowm1 + (c + 1), vl);

                vint32m1_t v10 = __riscv_vle32_v_i32m1(row0 + (c - 1), vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1(row0 + (c + 0), vl);
                vint32m1_t v12 = __riscv_vle32_v_i32m1(row0 + (c + 1), vl);

                vint32m1_t v20 = __riscv_vle32_v_i32m1(rowp1 + (c - 1), vl);
                vint32m1_t v21 = __riscv_vle32_v_i32m1(rowp1 + (c + 0), vl);
                vint32m1_t v22 = __riscv_vle32_v_i32m1(rowp1 + (c + 1), vl);

                vsum = __riscv_vadd_vv_i32m1(vsum, v00, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v01, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

                vint32m1_t venv = __riscv_vle32_v_i32m1((const int32_t *)env, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, venv, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out + base + c), vsum, vl);

                c += (int)vl;
                continue;
            }

            {
                int current = grid[base + c];
                if (current > left_max) {
                    left_max = current;
                }
                int right_max = right_max_buf[base + c];
                int envelope = (left_max < right_max) ? left_max : right_max;

                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) continue;
                    int nbase = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) continue;
                        local_sum += grid[nbase + nc];
                    }
                }
                out[base + c] = envelope + local_sum;
                ++c;
            }
        }
    }
}
