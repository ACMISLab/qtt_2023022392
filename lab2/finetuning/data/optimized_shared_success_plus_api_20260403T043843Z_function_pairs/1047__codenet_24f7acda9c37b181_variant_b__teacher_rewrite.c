/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1047
 * Dataset record id: teacher::codenet_24f7acda9c37b181_variant_b::grounded_direct_v1
 * sample_id: codenet_24f7acda9c37b181_variant_b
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
int sieve_prime_neighborhood(const int *grid, int rows, int cols, int max_value, unsigned char *is_prime, int *neighbor_prime_count) {
    if (!grid || !is_prime || !neighbor_prime_count || rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i + i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    int prime_cell_total = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int center = grid[r * cols + c];
            if (center >= 0 && center <= max_value && is_prime[center]) {
                prime_cell_total++;
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int local_prime_count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = grid[rr * cols + cc];
                    if (v >= 0 && v <= max_value && is_prime[v]) {
                        local_prime_count++;
                    }
                }
            }

            neighbor_prime_count[r * cols + c] = local_prime_count;
        }
    }

    return prime_cell_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_prime_neighborhood(const int *grid, int rows, int cols, int max_value, unsigned char *is_prime, int *neighbor_prime_count)
{
    if (!grid || !is_prime || !neighbor_prime_count || rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (int j = i + i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    int prime_cell_total = 0;

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *row_prev = buf0;
    int *row_curr = buf1;
    int *row_next = buf2;

    {
        int base = 0;
        for (int c = 0; c < cols; ++c) {
            int v = grid[base + c];
            int flag = (v >= 0 && v <= max_value && is_prime[v]) ? 1 : 0;
            row_curr[c] = flag;
            prime_cell_total += flag;
        }
    }

    if (rows > 1) {
        int base = cols;
        for (int c = 0; c < cols; ++c) {
            int v = grid[base + c];
            int flag = (v >= 0 && v <= max_value && is_prime[v]) ? 1 : 0;
            row_next[c] = flag;
            prime_cell_total += flag;
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int *ra = 0;
        const int *rb = 0;
        const int *rc = 0;
        int row_count = 0;

        if (rows == 1) {
            ra = row_curr;
            row_count = 1;
        } else if (r == 0) {
            ra = row_curr;
            rb = row_next;
            row_count = 2;
        } else if (r == rows - 1) {
            ra = row_prev;
            rb = row_curr;
            row_count = 2;
        } else {
            ra = row_prev;
            rb = row_curr;
            rc = row_next;
            row_count = 3;
        }

        int *out = neighbor_prime_count + r * cols;

        if (cols == 1) {
            int s = ra[0];
            if (row_count >= 2) s += rb[0];
            if (row_count == 3) s += rc[0];
            out[0] = s;
        } else if (cols == 2) {
            int s = ra[0] + ra[1];
            if (row_count >= 2) s += rb[0] + rb[1];
            if (row_count == 3) s += rc[0] + rc[1];
            out[0] = s;
            out[1] = s;
        } else {
            int left = ra[0] + ra[1];
            if (row_count >= 2) left += rb[0] + rb[1];
            if (row_count == 3) left += rc[0] + rc[1];
            out[0] = left;

            int c = 1;
            if (row_count == 1) {
                while (c < cols - 1) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - 1 - c));

                    vint32m1_t a0 = __riscv_vle32_v_i32m1(ra + c - 1, vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1(ra + c, vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1(ra + c + 1, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, a2, vl);

                    __riscv_vse32_v_i32m1(out + c, sum, vl);
                    c += (int)vl;
                }
            } else if (row_count == 2) {
                while (c < cols - 1) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - 1 - c));

                    vint32m1_t a0 = __riscv_vle32_v_i32m1(ra + c - 1, vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1(ra + c, vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1(ra + c + 1, vl);
                    vint32m1_t b0 = __riscv_vle32_v_i32m1(rb + c - 1, vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1(rb + c, vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1(rb + c + 1, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

                    __riscv_vse32_v_i32m1(out + c, sum, vl);
                    c += (int)vl;
                }
            } else {
                while (c < cols - 1) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - 1 - c));

                    vint32m1_t a0 = __riscv_vle32_v_i32m1(ra + c - 1, vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1(ra + c, vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1(ra + c + 1, vl);
                    vint32m1_t b0 = __riscv_vle32_v_i32m1(rb + c - 1, vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1(rb + c, vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1(rb + c + 1, vl);
                    vint32m1_t c0v = __riscv_vle32_v_i32m1(rc + c - 1, vl);
                    vint32m1_t c1v = __riscv_vle32_v_i32m1(rc + c, vl);
                    vint32m1_t c2v = __riscv_vle32_v_i32m1(rc + c + 1, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, c0v, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, c1v, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, c2v, vl);

                    __riscv_vse32_v_i32m1(out + c, sum, vl);
                    c += (int)vl;
                }
            }

            int right = ra[cols - 2] + ra[cols - 1];
            if (row_count >= 2) right += rb[cols - 2] + rb[cols - 1];
            if (row_count == 3) right += rc[cols - 2] + rc[cols - 1];
            out[cols - 1] = right;
        }

        if (rows > 1 && r < rows - 1) {
            int *tmp = row_prev;
            row_prev = row_curr;
            row_curr = row_next;
            row_next = tmp;

            if (r + 2 < rows) {
                int base = (r + 2) * cols;
                for (int c = 0; c < cols; ++c) {
                    int v = grid[base + c];
                    int flag = (v >= 0 && v <= max_value && is_prime[v]) ? 1 : 0;
                    row_next[c] = flag;
                    prime_cell_total += flag;
                }
            }
        }
    }

    return prime_cell_total;
}
