/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6457
 * Dataset record id: teacher::codenet_149aa6f7874e4b75_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_149aa6f7874e4b75_variant_b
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
int blocked_prime_neighborhood_sum(const int *matrix, int rows, int cols, int max_value, unsigned char *is_prime, int *out_sum) {
    if (!matrix || !is_prime || !out_sum || rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (int v = 0; v <= max_value; ++v) {
        is_prime[v] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; (long long)p * (long long)p <= max_value; ++p) {
        if (is_prime[p]) {
            for (int x = p * p; x <= max_value; x += p) {
                is_prime[x] = 0;
            }
        }
    }

    int prime_cell_count = 0;
    const int block = 8;

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * cols;

                for (int c = bc; c < c_end; ++c) {
                    int center = row_ptr[c];
                    if (center >= 0 && center <= max_value && is_prime[center]) {
                        ++prime_cell_count;
                    }

                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *nbr_row = matrix + rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            int val = nbr_row[cc];
                            if (val >= 0 && val <= max_value && is_prime[val]) {
                                sum += val;
                            }
                        }
                    }

                    out_sum[r * cols + c] = sum;
                }
            }
        }
    }

    return prime_cell_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_prime_neighborhood_sum(const int *matrix, int rows, int cols, int max_value, unsigned char *is_prime, int *out_sum)
{
    if (!matrix || !is_prime || !out_sum || rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (int v = 0; v <= max_value; ++v) {
        is_prime[v] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; (long long)p * (long long)p <= max_value; ++p) {
        if (is_prime[p]) {
            for (int x = p * p; x <= max_value; x += p) {
                is_prime[x] = 0;
            }
        }
    }

    int prime_cell_count = 0;
    const int block = 8;

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * cols;
                int *dst_ptr = out_sum + r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int center = row_ptr[c];
                    if (center >= 0 && center <= max_value && is_prime[center]) {
                        ++prime_cell_count;
                        dst_ptr[c] = center;
                    } else {
                        dst_ptr[c] = 0;
                    }
                }
            }
        }
    }

    int prev_src[cols];
    int curr_src[cols];
    int next_src[cols];
    int out_row[cols];

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(out_sum + c), vl);
        __riscv_vse32_v_i32m1((int32_t *)(curr_src + c), v, vl);
        c += (int)vl;
    }
    if (rows > 1) {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(out_sum + cols + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(next_src + c), v, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int *prev_ptr = (r > 0) ? prev_src : (const int *)0;
        const int *curr_ptr = curr_src;
        const int *next_ptr = (r + 1 < rows) ? next_src : (const int *)0;

        if (cols == 1) {
            int sum = curr_ptr[0];
            if (prev_ptr) {
                sum += prev_ptr[0];
            }
            if (next_ptr) {
                sum += next_ptr[0];
            }
            out_row[0] = sum;
        } else {
            int sum_left = curr_ptr[0] + curr_ptr[1];
            if (prev_ptr) {
                sum_left += prev_ptr[0] + prev_ptr[1];
            }
            if (next_ptr) {
                sum_left += next_ptr[0] + next_ptr[1];
            }
            out_row[0] = sum_left;

            int c = 1;
            int rem = cols - 2;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

                if (prev_ptr) {
                    vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(prev_ptr + c - 1), vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(prev_ptr + c), vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(prev_ptr + c + 1), vl);
                    vint32m1_t t = __riscv_vadd_vv_i32m1(a0, a1, vl);
                    t = __riscv_vadd_vv_i32m1(t, a2, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, t, vl);
                }

                {
                    vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(curr_ptr + c - 1), vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(curr_ptr + c), vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(curr_ptr + c + 1), vl);
                    vint32m1_t t = __riscv_vadd_vv_i32m1(b0, b1, vl);
                    t = __riscv_vadd_vv_i32m1(t, b2, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, t, vl);
                }

                if (next_ptr) {
                    vint32m1_t c0v = __riscv_vle32_v_i32m1((const int32_t *)(next_ptr + c - 1), vl);
                    vint32m1_t c1v = __riscv_vle32_v_i32m1((const int32_t *)(next_ptr + c), vl);
                    vint32m1_t c2v = __riscv_vle32_v_i32m1((const int32_t *)(next_ptr + c + 1), vl);
                    vint32m1_t t = __riscv_vadd_vv_i32m1(c0v, c1v, vl);
                    t = __riscv_vadd_vv_i32m1(t, c2v, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, t, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), v_sum, vl);
                c += (int)vl;
                rem -= (int)vl;
            }

            int last = cols - 1;
            int sum_right = curr_ptr[last - 1] + curr_ptr[last];
            if (prev_ptr) {
                sum_right += prev_ptr[last - 1] + prev_ptr[last];
            }
            if (next_ptr) {
                sum_right += next_ptr[last - 1] + next_ptr[last];
            }
            out_row[last] = sum_right;
        }

        int base = r * cols;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(out_row + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_sum + base + c), v, vl);
            c += (int)vl;
        }

        if (r + 1 < rows) {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vcurr = __riscv_vle32_v_i32m1((const int32_t *)(curr_src + c), vl);
                vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)(next_src + c), vl);
                __riscv_vse32_v_i32m1((int32_t *)(prev_src + c), vcurr, vl);
                __riscv_vse32_v_i32m1((int32_t *)(curr_src + c), vnext, vl);
                c += (int)vl;
            }
            if (r + 2 < rows) {
                const int *src = out_sum + (r + 2) * cols;
                for (int c = 0; c < cols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);
                    __riscv_vse32_v_i32m1((int32_t *)(next_src + c), v, vl);
                    c += (int)vl;
                }
            }
        }
    }

    return prime_cell_count;
}
