/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1103
 * Dataset record id: teacher::codenet_27390b7edfebc099_variant_b::grounded_direct_v1
 * sample_id: codenet_27390b7edfebc099_variant_b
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
void prime_neighborhood_score(const int *matrix, int rows, int cols, int max_value, unsigned char *is_prime, int *score) {
    if (!matrix || !is_prime || !score || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int v = 0; v <= max_value; ++v) {
        is_prime[v] = 1;
    }
    if (max_value >= 0) {
        is_prime[0] = 0;
    }
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p * p <= max_value; ++p) {
        if (!is_prime[p]) {
            continue;
        }
        for (int x = p * p; x <= max_value; x += p) {
            is_prime[x] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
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
                    int value = matrix[nr * cols + nc];
                    if (value >= 0 && value <= max_value && is_prime[value]) {
                        sum += value;
                    }
                }
            }
            score[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighborhood_score(const int *matrix, int rows, int cols, int max_value, unsigned char *is_prime, int *score)
{
    if (!matrix || !is_prime || !score || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    {
        size_t n = (size_t)max_value + 1u;
        size_t v = 0;
        while (v < n) {
            size_t vl = __riscv_vsetvl_e8m1(n - v);
            vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(is_prime + v), vone, vl);
            v += vl;
        }
    }
    if (max_value >= 0) {
        is_prime[0] = 0;
    }
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p * p <= max_value; ++p) {
        if (!is_prime[p]) {
            continue;
        }
        for (int x = p * p; x <= max_value; x += p) {
            is_prime[x] = 0;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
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
                        int value = matrix[nr * cols + nc];
                        if (value >= 0 && value <= max_value && is_prime[value]) {
                            sum += value;
                        }
                    }
                }
                score[r * cols + c] = sum;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int sum_top = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = dr;
            if (nr < 0 || nr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                int value = matrix[nr * cols + nc];
                if (value >= 0 && value <= max_value && is_prime[value]) {
                    sum_top += value;
                }
            }
        }
        score[c] = sum_top;
    }

    for (int c = 0; c < cols; ++c) {
        int sum_bottom = 0;
        int r = rows - 1;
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
                int value = matrix[nr * cols + nc];
                if (value >= 0 && value <= max_value && is_prime[value]) {
                    sum_bottom += value;
                }
            }
        }
        score[(rows - 1) * cols + c] = sum_bottom;
    }

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *row_prev = buf0;
    int *row_cur = buf1;
    int *row_next = buf2;

    for (int c = 0; c < cols; ++c) {
        int v0 = matrix[c];
        int v1 = matrix[cols + c];
        int v2 = matrix[2 * cols + c];
        row_prev[c] = (v0 >= 0 && v0 <= max_value && is_prime[v0]) ? v0 : 0;
        row_cur[c] = (v1 >= 0 && v1 <= max_value && is_prime[v1]) ? v1 : 0;
        row_next[c] = (v2 >= 0 && v2 <= max_value && is_prime[v2]) ? v2 : 0;
    }

    for (int r = 1; r <= rows - 2; ++r) {
        int sum_left = 0;
        {
            int c = 0;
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
                    int value = matrix[nr * cols + nc];
                    if (value >= 0 && value <= max_value && is_prime[value]) {
                        sum_left += value;
                    }
                }
            }
        }
        score[r * cols] = sum_left;

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c - 1), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c), vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c + 1), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c + 1), vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c - 1), vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c), vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c + 1), vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(a0, a1, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, a2, vl);

            vint32m1_t s1 = __riscv_vadd_vv_i32m1(b0, b1, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, b2, vl);

            vint32m1_t s2 = __riscv_vadd_vv_i32m1(d0, d1, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, d2, vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(s0, s1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, s2, vl);

            __riscv_vse32_v_i32m1((int32_t *)(score + r * cols + c), sumv, vl);
            c += (int)vl;
        }

        int sum_right = 0;
        {
            int cc = cols - 1;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = cc + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int value = matrix[nr * cols + nc];
                    if (value >= 0 && value <= max_value && is_prime[value]) {
                        sum_right += value;
                    }
                }
            }
        }
        score[r * cols + (cols - 1)] = sum_right;

        if (r < rows - 2) {
            int *tmp = row_prev;
            row_prev = row_cur;
            row_cur = row_next;
            row_next = tmp;

            int load_row = r + 2;
            int base = load_row * cols;
            for (int i = 0; i < cols; ++i) {
                int value = matrix[base + i];
                row_next[i] = (value >= 0 && value <= max_value && is_prime[value]) ? value : 0;
            }
        }
    }
}
