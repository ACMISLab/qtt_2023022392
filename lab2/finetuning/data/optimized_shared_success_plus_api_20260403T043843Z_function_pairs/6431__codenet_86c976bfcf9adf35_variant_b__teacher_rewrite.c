/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6431
 * Dataset record id: teacher::codenet_86c976bfcf9adf35_variant_b::minimal_main_loop_v1
 * sample_id: codenet_86c976bfcf9adf35_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int build_backtracked_block_neighborhood(const char *operations, int rows, int cols, int result[rows][cols]) {
    if (rows <= 0 || cols <= 0 || result == 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            result[r][c] = 0;
        }
    }

    int capacity = rows * cols;
    int history_r[capacity];
    int history_c[capacity];
    int end = 0;

    if (operations != 0) {
        for (int i = 0; operations[i] != '\0'; ++i) {
            char op = operations[i];
            if (op == 'B') {
                if (end > 0) {
                    --end;
                    int rr = history_r[end];
                    int cc = history_c[end];
                    result[rr][cc] = 0;
                }
            } else {
                if (end >= capacity) {
                    break;
                }
                int rr = end / cols;
                int cc = end - rr * cols;
                int value;
                if (op >= '0' && op <= '9') {
                    value = op - '0';
                } else if (op >= 'a' && op <= 'z') {
                    value = op - 'a' + 1;
                } else if (op >= 'A' && op <= 'Z') {
                    value = op - 'A' + 1;
                } else {
                    value = ((unsigned char)op) % 10;
                }
                result[rr][cc] = value;
                history_r[end] = rr;
                history_c[end] = cc;
                ++end;
            }
        }
    }

    int base[rows][cols];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            base[r][c] = result[r][c];
        }
    }

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) continue;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) continue;
                            sum += base[nr][nc];
                        }
                    }
                    result[r][c] = sum;
                }
            }
        }
    }

    return end;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_backtracked_block_neighborhood(const char *operations, int rows, int cols, int result[rows][cols])
{
    if (rows <= 0 || cols <= 0 || result == 0) {
        return 0;
    }

    const size_t vlmax_cols = __riscv_vsetvl_e32m1((size_t)cols);
    const vint32m1_t vzero_cols = __riscv_vmv_v_x_i32m1(0, vlmax_cols);

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c + (int)vlmax_cols <= cols) {
            __riscv_vse32_v_i32m1((int32_t *)&result[r][c], vzero_cols, vlmax_cols);
            c += (int)vlmax_cols;
        }
        if (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&result[r][c], vz, vl);
        }
    }

    int capacity = rows * cols;
    int history_r[capacity];
    int history_c[capacity];
    int end = 0;

    if (operations != 0) {
        for (int i = 0; operations[i] != '\0'; ++i) {
            char op = operations[i];
            if (op == 'B') {
                if (end > 0) {
                    --end;
                    int rr = history_r[end];
                    int cc = history_c[end];
                    result[rr][cc] = 0;
                }
            } else {
                if (end >= capacity) {
                    break;
                }
                int rr = end / cols;
                int cc = end - rr * cols;
                int value;
                if (op >= '0' && op <= '9') {
                    value = op - '0';
                } else if (op >= 'a' && op <= 'z') {
                    value = op - 'a' + 1;
                } else if (op >= 'A' && op <= 'Z') {
                    value = op - 'A' + 1;
                } else {
                    value = ((unsigned char)op) % 10;
                }
                result[rr][cc] = value;
                history_r[end] = rr;
                history_c[end] = cc;
                ++end;
            }
        }
    }

    int base[rows][cols];
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c + (int)vlmax_cols <= cols) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&result[r][c], vlmax_cols);
            __riscv_vse32_v_i32m1((int32_t *)&base[r][c], v, vlmax_cols);
            c += (int)vlmax_cols;
        }
        if (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&result[r][c], vl);
            __riscv_vse32_v_i32m1((int32_t *)&base[r][c], v, vl);
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    const int32_t *rowp = (const int32_t *)&base[nr][0];
                    vint32m1_t vlft = __riscv_vle32_v_i32m1(rowp + (c - 1), vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1(rowp + c, vl);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1(rowp + (c + 1), vl);
                    vint32m1_t s = __riscv_vadd_vv_i32m1(vlft, vmid, vl);
                    s = __riscv_vadd_vv_i32m1(s, vrgt, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, s, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)&result[r][c], acc, vl);
                c += (int)vl;
            }
        }

        {
            int c0 = 0;
            int sum0 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c0 + dc;
                    if (nc < 0 || nc >= cols) continue;
                    sum0 += base[nr][nc];
                }
            }
            result[r][c0] = sum0;
        }

        if (cols > 1) {
            int c1 = cols - 1;
            int sum1 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c1 + dc;
                    if (nc < 0 || nc >= cols) continue;
                    sum1 += base[nr][nc];
                }
            }
            result[r][c1] = sum1;
        }
    }

    return end;
}
