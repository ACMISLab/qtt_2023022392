/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5233
 * Dataset record id: teacher::codenet_cf270b22452d5cb2_variant_b::grounded_direct_v1
 * sample_id: codenet_cf270b22452d5cb2_variant_b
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
void decode_block_neighborhood(int rows, int cols, const char src[rows][cols], long long out[rows][cols]) {
    long long block_value[rows][cols];

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int block_col = (j / 4) * 4;
            long long value = 0;
            int sign = 1;

            for (int k = block_col; k < block_col + 4 && k < cols; ++k) {
                char ch = src[i][k];
                if (ch == '-' && value == 0) {
                    sign = -1;
                } else if (ch >= '0' && ch <= '9') {
                    value = value * 10 + (long long)(ch - '0');
                }
            }

            block_value[i][j] = sign * value;
        }
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            long long acc = 0;

            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                if (r < 0 || r >= rows) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int c = j + dj;
                    if (c < 0 || c >= cols) {
                        continue;
                    }
                    acc += block_value[r][c];
                }
            }

            out[i][j] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void decode_block_neighborhood(int rows, int cols, const char src[rows][cols], long long out[rows][cols])
{
    int64_t block_value[rows][cols];

    for (int i = 0; i < rows; ++i) {
        for (int block_col = 0; block_col < cols; block_col += 4) {
            long long value = 0;
            int sign = 1;
            int block_end = block_col + 4;
            if (block_end > cols) {
                block_end = cols;
            }

            for (int k = block_col; k < block_end; ++k) {
                char ch = src[i][k];
                if (ch == '-' && value == 0) {
                    sign = -1;
                } else if (ch >= '0' && ch <= '9') {
                    value = value * 10 + (long long)(ch - '0');
                }
            }

            long long parsed = (long long)sign * value;
            int j = block_col;
            while (j < block_end) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(block_end - j));
                vint64m1_t fill = __riscv_vmv_v_x_i64m1((int64_t)parsed, vl);
                __riscv_vse64_v_i64m1(&block_value[i][j], fill, vl);
                j += (int)vl;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                long long acc = 0;
                for (int di = -1; di <= 1; ++di) {
                    int r = i + di;
                    if (r < 0 || r >= rows) {
                        continue;
                    }
                    for (int dj = -1; dj <= 1; ++dj) {
                        int c = j + dj;
                        if (c < 0 || c >= cols) {
                            continue;
                        }
                        acc += (long long)block_value[r][c];
                    }
                }
                out[i][j] = acc;
            }
        }
        return;
    }

    for (int j = 0; j < cols; ++j) {
        long long acc = 0;
        for (int di = -1; di <= 1; ++di) {
            int r = di;
            if (r < 0 || r >= rows) {
                continue;
            }
            for (int dj = -1; dj <= 1; ++dj) {
                int c = j + dj;
                if (c < 0 || c >= cols) {
                    continue;
                }
                acc += (long long)block_value[r][c];
            }
        }
        out[0][j] = acc;
    }

    for (int i = 1; i < rows - 1; ++i) {
        {
            long long acc = 0;
            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                for (int dj = -1; dj <= 1; ++dj) {
                    int c = dj;
                    if (c < 0 || c >= cols) {
                        continue;
                    }
                    acc += (long long)block_value[r][c];
                }
            }
            out[i][0] = acc;
        }

        const int64_t *up = &block_value[i - 1][0];
        const int64_t *mid = &block_value[i][0];
        const int64_t *down = &block_value[i + 1][0];

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)((cols - 1) - j));

            vint64m1_t sum = __riscv_vle64_v_i64m1(up + (j - 1), vl);
            sum = __riscv_vadd_vv_i64m1(sum, __riscv_vle64_v_i64m1(up + j, vl), vl);
            sum = __riscv_vadd_vv_i64m1(sum, __riscv_vle64_v_i64m1(up + (j + 1), vl), vl);

            sum = __riscv_vadd_vv_i64m1(sum, __riscv_vle64_v_i64m1(mid + (j - 1), vl), vl);
            sum = __riscv_vadd_vv_i64m1(sum, __riscv_vle64_v_i64m1(mid + j, vl), vl);
            sum = __riscv_vadd_vv_i64m1(sum, __riscv_vle64_v_i64m1(mid + (j + 1), vl), vl);

            sum = __riscv_vadd_vv_i64m1(sum, __riscv_vle64_v_i64m1(down + (j - 1), vl), vl);
            sum = __riscv_vadd_vv_i64m1(sum, __riscv_vle64_v_i64m1(down + j, vl), vl);
            sum = __riscv_vadd_vv_i64m1(sum, __riscv_vle64_v_i64m1(down + (j + 1), vl), vl);

            __riscv_vse64_v_i64m1((int64_t *)&out[i][j], sum, vl);
            j += (int)vl;
        }

        {
            long long acc = 0;
            int j_last = cols - 1;
            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                for (int dj = -1; dj <= 1; ++dj) {
                    int c = j_last + dj;
                    if (c < 0 || c >= cols) {
                        continue;
                    }
                    acc += (long long)block_value[r][c];
                }
            }
            out[i][j_last] = acc;
        }
    }

    for (int j = 0; j < cols; ++j) {
        long long acc = 0;
        int base_r = rows - 1;
        for (int di = -1; di <= 1; ++di) {
            int r = base_r + di;
            if (r < 0 || r >= rows) {
                continue;
            }
            for (int dj = -1; dj <= 1; ++dj) {
                int c = j + dj;
                if (c < 0 || c >= cols) {
                    continue;
                }
                acc += (long long)block_value[r][c];
            }
        }
        out[rows - 1][j] = acc;
    }
}
