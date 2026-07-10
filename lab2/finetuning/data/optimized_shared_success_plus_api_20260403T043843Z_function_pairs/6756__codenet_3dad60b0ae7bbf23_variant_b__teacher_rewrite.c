/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6756
 * Dataset record id: teacher::codenet_3dad60b0ae7bbf23_variant_b::grounded_direct_v1
 * sample_id: codenet_3dad60b0ae7bbf23_variant_b
 * split: val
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
void matrix_prime_neighborhood_score(const int *matrix, int rows, int cols, int max_value, int *score, unsigned char *is_prime)
{
    if (matrix == 0 || score == 0 || is_prime == 0 || rows <= 0 || cols <= 0 || max_value <= 0) {
        return;
    }

    for (int i = 0; i < max_value; ++i) {
        is_prime[i] = 1;
    }
    if (max_value > 0) {
        is_prime[0] = 0;
    }
    if (max_value > 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; i < max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i + i; j < max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int nbase = rr * cols;

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = matrix[nbase + cc];
                    if (v >= 0 && v < max_value && is_prime[v]) {
                        sum += (dr == 0 && dc == 0) ? 2 : 1;
                    }
                }
            }

            score[idx] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_prime_neighborhood_score(const int *matrix, int rows, int cols, int max_value, int *score, unsigned char *is_prime)
{
    if (matrix == 0 || score == 0 || is_prime == 0 || rows <= 0 || cols <= 0 || max_value <= 0) {
        return;
    }

    for (int i = 0; i < max_value;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(max_value - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1(is_prime + i, vone, vl);
        i += (int)vl;
    }
    if (max_value > 0) {
        is_prime[0] = 0;
    }
    if (max_value > 1) {
        is_prime[1] = 0;
    }
    for (int i = 2; i < max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i + i; j < max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    if (rows == 1 || cols == 1) {
        for (int r = 0; r < rows; ++r) {
            int base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = base + c;
                int sum = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int nbase = rr * cols;

                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }

                        int v = matrix[nbase + cc];
                        if ((unsigned)v < (unsigned)max_value && is_prime[v]) {
                            sum += (dr == 0 && dc == 0) ? 2 : 1;
                        }
                    }
                }

                score[idx] = sum;
            }
        }
        return;
    }

    int *flag0 = (int *)__builtin_alloca((size_t)cols * sizeof(int));
    int *flag1 = (int *)__builtin_alloca((size_t)cols * sizeof(int));
    int *flag2 = (int *)__builtin_alloca((size_t)cols * sizeof(int));

    {
        const int *row = matrix;
        for (int c = 0; c < cols; ++c) {
            int v = row[c];
            flag0[c] = ((unsigned)v < (unsigned)max_value && is_prime[v]) ? 1 : 0;
        }
    }
    {
        const int *row = matrix + cols;
        for (int c = 0; c < cols; ++c) {
            int v = row[c];
            flag1[c] = ((unsigned)v < (unsigned)max_value && is_prime[v]) ? 1 : 0;
        }
    }
    if (rows > 2) {
        const int *row = matrix + 2 * cols;
        for (int c = 0; c < cols; ++c) {
            int v = row[c];
            flag2[c] = ((unsigned)v < (unsigned)max_value && is_prime[v]) ? 1 : 0;
        }
    }

    {
        int base = 0;
        score[base + 0] = flag0[0] + flag0[1] + flag1[0] + flag1[1] + flag0[0];
        for (int c = 1; c < cols - 1; ++c) {
            int sum = flag0[c - 1] + flag0[c] + flag0[c + 1] + flag1[c - 1] + flag1[c] + flag1[c + 1];
            sum += flag0[c];
            score[base + c] = sum;
        }
        score[base + (cols - 1)] = flag0[cols - 2] + flag0[cols - 1] + flag1[cols - 2] + flag1[cols - 1] + flag0[cols - 1];
    }

    if (rows == 2) {
        int base = cols;
        score[base + 0] = flag0[0] + flag0[1] + flag1[0] + flag1[1] + flag1[0];
        for (int c = 1; c < cols - 1; ++c) {
            int sum = flag0[c - 1] + flag0[c] + flag0[c + 1] + flag1[c - 1] + flag1[c] + flag1[c + 1];
            sum += flag1[c];
            score[base + c] = sum;
        }
        score[base + (cols - 1)] = flag0[cols - 2] + flag0[cols - 1] + flag1[cols - 2] + flag1[cols - 1] + flag1[cols - 1];
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int base = r * cols;

        score[base + 0] = flag0[0] + flag0[1] + flag1[0] + flag1[1] + flag2[0] + flag2[1] + flag1[0];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v0l = __riscv_vle32_v_i32m1(flag0 + (c - 1), vl);
            vint32m1_t v0c = __riscv_vle32_v_i32m1(flag0 + c, vl);
            vint32m1_t v0r = __riscv_vle32_v_i32m1(flag0 + (c + 1), vl);

            vint32m1_t v1l = __riscv_vle32_v_i32m1(flag1 + (c - 1), vl);
            vint32m1_t v1c = __riscv_vle32_v_i32m1(flag1 + c, vl);
            vint32m1_t v1r = __riscv_vle32_v_i32m1(flag1 + (c + 1), vl);

            vint32m1_t v2l = __riscv_vle32_v_i32m1(flag2 + (c - 1), vl);
            vint32m1_t v2c = __riscv_vle32_v_i32m1(flag2 + c, vl);
            vint32m1_t v2r = __riscv_vle32_v_i32m1(flag2 + (c + 1), vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v0l, v0c, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v0r, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v1l, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v1c, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v1r, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v2l, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v2c, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v2r, vl);

            vsum = __riscv_vadd_vv_i32m1(vsum, v1c, vl);
            __riscv_vse32_v_i32m1(score + base + c, vsum, vl);

            c += (int)vl;
        }

        score[base + (cols - 1)] = flag0[cols - 2] + flag0[cols - 1] + flag1[cols - 2] + flag1[cols - 1] + flag2[cols - 2] + flag2[cols - 1] + flag1[cols - 1];

        int *old = flag0;
        flag0 = flag1;
        flag1 = flag2;
        flag2 = old;

        int rr = r + 2;
        if (rr < rows) {
            const int *row = matrix + rr * cols;
            for (int cc = 0; cc < cols; ++cc) {
                int v = row[cc];
                flag2[cc] = ((unsigned)v < (unsigned)max_value && is_prime[v]) ? 1 : 0;
            }
        }
    }

    {
        int base = (rows - 1) * cols;
        score[base + 0] = flag0[0] + flag0[1] + flag1[0] + flag1[1] + flag1[0];
        for (int c = 1; c < cols - 1; ++c) {
            int sum = flag0[c - 1] + flag0[c] + flag0[c + 1] + flag1[c - 1] + flag1[c] + flag1[c + 1];
            sum += flag1[c];
            score[base + c] = sum;
        }
        score[base + (cols - 1)] = flag0[cols - 2] + flag0[cols - 1] + flag1[cols - 2] + flag1[cols - 1] + flag1[cols - 1];
    }
}
