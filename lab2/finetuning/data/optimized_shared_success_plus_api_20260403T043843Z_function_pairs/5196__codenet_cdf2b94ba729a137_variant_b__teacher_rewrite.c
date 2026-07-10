/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5196
 * Dataset record id: teacher::codenet_cdf2b94ba729a137_variant_b::grounded_direct_v1
 * sample_id: codenet_cdf2b94ba729a137_variant_b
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
void prime_neighbor_block_sum(const int *matrix, int rows, int cols, int max_value, unsigned char *prime_flags, int *output) {
    int i, br, bc, r, c;
    if (!matrix || !prime_flags || !output || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (i = 0; i <= max_value; ++i) {
        prime_flags[i] = 1;
    }
    prime_flags[0] = 0;
    if (max_value >= 1) {
        prime_flags[1] = 0;
    }

    for (i = 4; i <= max_value; i += 2) {
        prime_flags[i] = 0;
    }
    for (i = 3; (long long)i * (long long)i <= max_value; i += 2) {
        if (prime_flags[i]) {
            long long j;
            for (j = (long long)i * (long long)i; j <= max_value; j += i) {
                prime_flags[(int)j] = 0;
            }
        }
    }

    for (br = 0; br < rows; br += 4) {
        int r_end = br + 4 < rows ? br + 4 : rows;
        for (bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4 < cols ? bc + 4 : cols;
            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int dr, dc;
                    for (dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            int v;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            v = matrix[nr * cols + nc];
                            if (v > 1 && v <= max_value && prime_flags[v]) {
                                sum += v;
                            }
                        }
                    }
                    output[r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighbor_block_sum(const int *matrix, int rows, int cols, int max_value, unsigned char *prime_flags, int *output)
{
    int i;
    if (!matrix || !prime_flags || !output || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (i = 0; i <= max_value; ++i) {
        prime_flags[i] = 1;
    }
    prime_flags[0] = 0;
    if (max_value >= 1) {
        prime_flags[1] = 0;
    }

    for (i = 4; i <= max_value; i += 2) {
        prime_flags[i] = 0;
    }
    for (i = 3; (long long)i * (long long)i <= max_value; i += 2) {
        if (prime_flags[i]) {
            long long j;
            for (j = (long long)i * (long long)i; j <= max_value; j += i) {
                prime_flags[(int)j] = 0;
            }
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
                        int v = matrix[nr * cols + nc];
                        if (v > 1 && v <= max_value && prime_flags[v]) {
                            sum += v;
                        }
                    }
                }
                output[r * cols + c] = sum;
            }
        }
        return;
    }

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *prev = buf0;
    int *curr = buf1;
    int *next = buf2;

    int base = 0;
    for (int c = 0; c < cols; ++c) {
        int v = matrix[base + c];
        prev[c] = (v > 1 && v <= max_value && prime_flags[v]) ? v : 0;
    }
    base = cols;
    for (int c = 0; c < cols; ++c) {
        int v = matrix[base + c];
        curr[c] = (v > 1 && v <= max_value && prime_flags[v]) ? v : 0;
    }
    base = 2 * cols;
    for (int c = 0; c < cols; ++c) {
        int v = matrix[base + c];
        next[c] = (v > 1 && v <= max_value && prime_flags[v]) ? v : 0;
    }

    for (int c = 0; c < cols; ++c) {
        int c0 = (c > 0) ? (c - 1) : c;
        int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);
        int sum = 0;
        for (int nc = c0; nc <= c1; ++nc) {
            sum += prev[nc];
            sum += curr[nc];
        }
        output[c] = sum;
    }

    for (int r = 1; r <= rows - 2; ++r) {
        int row_off = r * cols;

        output[row_off] = prev[0] + prev[1] + curr[0] + curr[1] + next[0] + next[1];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t sumv = __riscv_vle32_v_i32m1(prev + c - 1, vl);
            vint32m1_t v = __riscv_vle32_v_i32m1(prev + c, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
            v = __riscv_vle32_v_i32m1(prev + c + 1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);

            vint32m1_t tmp = __riscv_vle32_v_i32m1(curr + c - 1, vl);
            v = __riscv_vle32_v_i32m1(curr + c, vl);
            tmp = __riscv_vadd_vv_i32m1(tmp, v, vl);
            v = __riscv_vle32_v_i32m1(curr + c + 1, vl);
            tmp = __riscv_vadd_vv_i32m1(tmp, v, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, tmp, vl);

            tmp = __riscv_vle32_v_i32m1(next + c - 1, vl);
            v = __riscv_vle32_v_i32m1(next + c, vl);
            tmp = __riscv_vadd_vv_i32m1(tmp, v, vl);
            v = __riscv_vle32_v_i32m1(next + c + 1, vl);
            tmp = __riscv_vadd_vv_i32m1(tmp, v, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, tmp, vl);

            __riscv_vse32_v_i32m1(output + row_off + c, sumv, vl);
            c += (int)vl;
        }

        output[row_off + cols - 1] =
            prev[cols - 2] + prev[cols - 1] +
            curr[cols - 2] + curr[cols - 1] +
            next[cols - 2] + next[cols - 1];

        if (r < rows - 2) {
            int *tmp = prev;
            prev = curr;
            curr = next;
            next = tmp;

            int src_row = r + 2;
            int src_off = src_row * cols;
            for (int k = 0; k < cols; ++k) {
                int v = matrix[src_off + k];
                next[k] = (v > 1 && v <= max_value && prime_flags[v]) ? v : 0;
            }
        }
    }

    int last_off = (rows - 1) * cols;
    for (int c = 0; c < cols; ++c) {
        int c0 = (c > 0) ? (c - 1) : c;
        int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);
        int sum = 0;
        for (int nc = c0; nc <= c1; ++nc) {
            sum += curr[nc];
            sum += next[nc];
        }
        output[last_off + c] = sum;
    }
}
