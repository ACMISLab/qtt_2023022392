/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2499
 * Dataset record id: teacher::codenet_5a8a23a4c5672670_variant_b::grounded_direct_v1
 * sample_id: codenet_5a8a23a4c5672670_variant_b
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
int max_unique_row_window_neighborhood(const int *matrix, int rows, int cols, int value_limit, int *value_used, int *window_map) {
    if (matrix == 0 || value_used == 0 || window_map == 0 || rows <= 0 || cols <= 0 || value_limit <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int v = 0; v < value_limit; ++v) {
            value_used[v] = 0;
        }

        int left = 0;
        int window_sum = 0;

        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int cur = matrix[idx];

            if (cur < 0 || cur >= value_limit) {
                while (left < c) {
                    int old = matrix[r * cols + left];
                    if (old >= 0 && old < value_limit) {
                        value_used[old] = 0;
                        window_sum -= old;
                    }
                    ++left;
                }
                left = c + 1;
                window_sum = 0;
                window_map[idx] = 0;
                continue;
            }

            while (value_used[cur] != 0) {
                int old = matrix[r * cols + left];
                value_used[old] = 0;
                window_sum -= old;
                ++left;
            }

            value_used[cur] = 1;
            window_sum += cur;
            window_map[idx] = window_sum;
        }
    }

    int best = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int local = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local += window_map[rr * cols + cc];
                }
            }
            if (local > best) {
                best = local;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_unique_row_window_neighborhood(const int *matrix, int rows, int cols, int value_limit, int *value_used, int *window_map)
{
    if (matrix == 0 || value_used == 0 || window_map == 0 || rows <= 0 || cols <= 0 || value_limit <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int v = 0; v < value_limit; ++v) {
            value_used[v] = 0;
        }

        int left = 0;
        int window_sum = 0;

        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int cur = matrix[idx];

            if (cur < 0 || cur >= value_limit) {
                while (left < c) {
                    int old = matrix[r * cols + left];
                    if (old >= 0 && old < value_limit) {
                        value_used[old] = 0;
                        window_sum -= old;
                    }
                    ++left;
                }
                left = c + 1;
                window_sum = 0;
                window_map[idx] = 0;
                continue;
            }

            while (value_used[cur] != 0) {
                int old = matrix[r * cols + left];
                value_used[old] = 0;
                window_sum -= old;
                ++left;
            }

            value_used[cur] = 1;
            window_sum += cur;
            window_map[idx] = window_sum;
        }
    }

    int best_scalar = 0;
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int local = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        local += window_map[rr * cols + cc];
                    }
                }
                if (local > best_scalar) {
                    best_scalar = local;
                }
            }
        }
        return best_scalar;
    }

    const int interior_len = cols - 2;
    const size_t vl = __riscv_vsetvl_e32m1((size_t)interior_len);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vbest = vzero;

    for (int r = 0; r < rows; ++r) {
        const int *row_prev = (r > 0) ? (window_map + (r - 1) * cols) : 0;
        const int *row_cur = window_map + r * cols;
        const int *row_next = (r + 1 < rows) ? (window_map + (r + 1) * cols) : 0;

        int local0 = row_cur[0] + row_cur[1];
        int locall = row_cur[cols - 2] + row_cur[cols - 1];
        if (row_prev) {
            local0 += row_prev[0] + row_prev[1];
            locall += row_prev[cols - 2] + row_prev[cols - 1];
        }
        if (row_next) {
            local0 += row_next[0] + row_next[1];
            locall += row_next[cols - 2] + row_next[cols - 1];
        }
        if (local0 > best_scalar) {
            best_scalar = local0;
        }
        if (locall > best_scalar) {
            best_scalar = locall;
        }

        int offset = 0;
        for (; offset + (int)vl <= interior_len; offset += (int)vl) {
            const int c = 1 + offset;
            vint32m1_t vlocal = vzero;

            if (row_prev) {
                vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c - 1), vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c), vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c + 1), vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(a0, a1, vl);
                vs = __riscv_vadd_vv_i32m1(vs, a2, vl);
                vlocal = __riscv_vadd_vv_i32m1(vlocal, vs, vl);
            }

            {
                vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c - 1), vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c), vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c + 1), vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(a0, a1, vl);
                vs = __riscv_vadd_vv_i32m1(vs, a2, vl);
                vlocal = __riscv_vadd_vv_i32m1(vlocal, vs, vl);
            }

            if (row_next) {
                vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c - 1), vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c), vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c + 1), vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(a0, a1, vl);
                vs = __riscv_vadd_vv_i32m1(vs, a2, vl);
                vlocal = __riscv_vadd_vv_i32m1(vlocal, vs, vl);
            }

            vbest = __riscv_vmax_vv_i32m1(vbest, vlocal, vl);
        }

        for (int c = 1 + offset; c < cols - 1; ++c) {
            int local = row_cur[c - 1] + row_cur[c] + row_cur[c + 1];
            if (row_prev) {
                local += row_prev[c - 1] + row_prev[c] + row_prev[c + 1];
            }
            if (row_next) {
                local += row_next[c - 1] + row_next[c] + row_next[c + 1];
            }
            if (local > best_scalar) {
                best_scalar = local;
            }
        }
    }

    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vbest, vzero, vl);
    int best_vec = __riscv_vmv_x_s_i32m1_i32(red);
    return (best_vec > best_scalar) ? best_vec : best_scalar;
}
