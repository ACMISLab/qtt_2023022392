/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1935
 * Dataset record id: teacher::codenet_4561453c85d308dc_variant_b::grounded_direct_v1
 * sample_id: codenet_4561453c85d308dc_variant_b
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
int prime_neighborhood_block_sum(const int *matrix, int rows, int cols, int max_value, unsigned char *vis, int *primes, int *out) {
    if (!matrix || !vis || !primes || !out || rows <= 0 || cols <= 0 || max_value < 2) {
        return 0;
    }

    int prime_count = 0;
    for (int i = 0; i <= max_value; ++i) {
        vis[i] = 0;
    }
    vis[0] = 1;
    vis[1] = 1;

    for (int i = 2; i * i <= max_value; ++i) {
        if (!vis[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                vis[j] = 1;
            }
        }
    }

    for (int i = 2; i <= max_value; ++i) {
        if (!vis[i]) {
            primes[prime_count++] = i;
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            int v = matrix[rr * cols + cc];
                            if (v >= 2 && v <= max_value && !vis[v]) {
                                sum += v;
                            }
                        }
                    }

                    out[r * cols + c] = sum;
                }
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_neighborhood_block_sum(const int *matrix, int rows, int cols, int max_value, unsigned char *vis, int *primes, int *out)
{
    if (!matrix || !vis || !primes || !out || rows <= 0 || cols <= 0 || max_value < 2) {
        return 0;
    }

    int prime_count = 0;
    for (int i = 0; i <= max_value; ++i) {
        vis[i] = 0;
    }
    vis[0] = 1;
    vis[1] = 1;

    for (int i = 2; i * i <= max_value; ++i) {
        if (!vis[i]) {
            for (int j = i * i; j <= max_value; j += i) {
                vis[j] = 1;
            }
        }
    }

    for (int i = 2; i <= max_value; ++i) {
        if (!vis[i]) {
            primes[prime_count++] = i;
        }
    }

    int row_buf0[cols];
    int row_buf1[cols];
    int row_buf2[cols];
    int *prev = row_buf0;
    int *cur = row_buf1;
    int *next = row_buf2;

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prev + c), vzero, vl);
        c += (int)vl;
    }

    {
        const int *src = matrix;
        for (int c = 0; c < cols; ++c) {
            int v = src[c];
            cur[c] = (v >= 2 && v <= max_value && !vis[v]) ? v : 0;
        }
    }

    if (rows > 1) {
        const int *src = matrix + cols;
        for (int c = 0; c < cols; ++c) {
            int v = src[c];
            next[c] = (v >= 2 && v <= max_value && !vis[v]) ? v : 0;
        }
    } else {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(next + c), vzero, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + r * cols;

        if (cols == 1) {
            out_row[0] = prev[0] + cur[0] + next[0];
        } else {
            int left_sum = prev[0] + prev[1] + cur[0] + cur[1] + next[0] + next[1];
            out_row[0] = left_sum;

            if (cols > 2) {
                int c = 1;
                size_t rem = (size_t)(cols - 2);
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1(rem);

                    vint32m1_t p0 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c - 1), vl);
                    vint32m1_t p1 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c), vl);
                    vint32m1_t p2 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c + 1), vl);

                    vint32m1_t q0 = __riscv_vle32_v_i32m1((const int32_t *)(cur + c - 1), vl);
                    vint32m1_t q1 = __riscv_vle32_v_i32m1((const int32_t *)(cur + c), vl);
                    vint32m1_t q2 = __riscv_vle32_v_i32m1((const int32_t *)(cur + c + 1), vl);

                    vint32m1_t n0 = __riscv_vle32_v_i32m1((const int32_t *)(next + c - 1), vl);
                    vint32m1_t n1 = __riscv_vle32_v_i32m1((const int32_t *)(next + c), vl);
                    vint32m1_t n2 = __riscv_vle32_v_i32m1((const int32_t *)(next + c + 1), vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, q0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, q1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, q2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(out_row + c), sum, vl);

                    c += (int)vl;
                    rem -= vl;
                }
            }

            int right = cols - 1;
            int right_sum = prev[right - 1] + prev[right] +
                            cur[right - 1] + cur[right] +
                            next[right - 1] + next[right];
            out_row[right] = right_sum;
        }

        int *tmp = prev;
        prev = cur;
        cur = next;
        next = tmp;

        int src_row = r + 2;
        if (src_row < rows) {
            const int *src = matrix + src_row * cols;
            for (int c = 0; c < cols; ++c) {
                int v = src[c];
                next[c] = (v >= 2 && v <= max_value && !vis[v]) ? v : 0;
            }
        } else {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(next + c), vzero, vl);
                c += (int)vl;
            }
        }
    }

    return prime_count;
}
