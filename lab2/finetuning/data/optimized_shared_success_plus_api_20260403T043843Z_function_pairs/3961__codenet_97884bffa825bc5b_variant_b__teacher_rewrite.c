/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3961
 * Dataset record id: teacher::codenet_97884bffa825bc5b_variant_b::grounded_direct_v1
 * sample_id: codenet_97884bffa825bc5b_variant_b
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
void prime_neighbor_heatmap(const int *src, int rows, int cols, int max_value, int *is_composite, int *prime_pool, int *dst) {
    int total_cells = rows * cols;
    for (int i = 0; i < total_cells; ++i) {
        dst[i] = 0;
    }
    if (rows <= 0 || cols <= 0 || max_value < 2) {
        return;
    }

    for (int v = 0; v <= max_value; ++v) {
        is_composite[v] = 0;
    }
    is_composite[0] = 1;
    if (max_value >= 1) {
        is_composite[1] = 1;
    }

    int prime_count = 0;
    for (int n = 2; n <= max_value; ++n) {
        if (!is_composite[n]) {
            prime_pool[prime_count++] = n;
        }
        for (int k = 0; k < prime_count; ++k) {
            long long prod = (long long)n * (long long)prime_pool[k];
            if (prod > max_value) {
                break;
            }
            is_composite[(int)prod] = 1;
            if (n % prime_pool[k] == 0) {
                break;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int r_begin = (r > 0) ? (r - 1) : r;
            int r_end = (r + 1 < rows) ? (r + 1) : r;
            int c_begin = (c > 0) ? (c - 1) : c;
            int c_end = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                const int *row_ptr = src + rr * cols;
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    int x = row_ptr[cc];
                    if (x >= 2 && x <= max_value && !is_composite[x]) {
                        sum += x;
                    }
                }
            }
            dst[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighbor_heatmap(const int *src, int rows, int cols, int max_value, int *is_composite, int *prime_pool, int *dst)
{
    int total_cells = rows * cols;
    int zi = 0;
    while (zi < total_cells) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_cells - zi));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + zi), vz, vl);
        zi += (int)vl;
    }

    if (rows <= 0 || cols <= 0 || max_value < 2) {
        return;
    }

    for (int v = 0; v <= max_value; ++v) {
        is_composite[v] = 0;
    }
    is_composite[0] = 1;
    if (max_value >= 1) {
        is_composite[1] = 1;
    }

    int prime_count = 0;
    for (int n = 2; n <= max_value; ++n) {
        if (!is_composite[n]) {
            prime_pool[prime_count++] = n;
        }
        for (int k = 0; k < prime_count; ++k) {
            long long prod = (long long)n * (long long)prime_pool[k];
            if (prod > max_value) {
                break;
            }
            is_composite[(int)prod] = 1;
            if (n % prime_pool[k] == 0) {
                break;
            }
        }
    }

    int row0[cols];
    int row1[cols];
    int row2[cols];

    const int *src_row0 = src;
    for (int c = 0; c < cols; ++c) {
        int x = src_row0[c];
        row0[c] = (x >= 2 && x <= max_value && !is_composite[x]) ? x : 0;
    }

    if (rows == 1) {
        int *out = dst;
        if (cols == 1) {
            out[0] = row0[0];
        } else {
            out[0] = row0[0] + row0[1];
            if (cols > 2) {
                int c = 1;
                int remaining = cols - 2;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vint32m1_t r0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c - 1), vl);
                    vint32m1_t r1 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
                    vint32m1_t r2 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(r0, r1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, r2, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(out + c), sum, vl);

                    c += (int)vl;
                    remaining -= (int)vl;
                }
            }
            out[cols - 1] = row0[cols - 2] + row0[cols - 1];
        }
        return;
    }

    const int *src_row1 = src + cols;
    for (int c = 0; c < cols; ++c) {
        int x = src_row1[c];
        row1[c] = (x >= 2 && x <= max_value && !is_composite[x]) ? x : 0;
    }

    {
        int *out = dst;
        if (cols == 1) {
            out[0] = row0[0] + row1[0];
        } else {
            out[0] = row0[0] + row1[0] + row0[1] + row1[1];

            if (cols > 2) {
                int c = 1;
                int remaining = cols - 2;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vint32m1_t u0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c - 1), vl);
                    vint32m1_t u1 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
                    vint32m1_t u2 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);

                    vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c - 1), vl);
                    vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
                    vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(u0, u1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, u2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, m2, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(out + c), sum, vl);

                    c += (int)vl;
                    remaining -= (int)vl;
                }
            }

            out[cols - 1] = row0[cols - 2] + row1[cols - 2] + row0[cols - 1] + row1[cols - 1];
        }
    }

    if (rows == 2) {
        int *out = dst + cols;
        int c = 0;
        int remaining = cols;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(dst + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + c), v, vl);
            c += (int)vl;
            remaining -= (int)vl;
        }
        return;
    }

    const int *src_row2 = src + 2 * cols;
    for (int c = 0; c < cols; ++c) {
        int x = src_row2[c];
        row2[c] = (x >= 2 && x <= max_value && !is_composite[x]) ? x : 0;
    }

    int *up = row0;
    int *mid = row1;
    int *down = row2;

    for (int r = 1; r <= rows - 2; ++r) {
        int *out = dst + r * cols;

        if (cols == 1) {
            out[0] = up[0] + mid[0] + down[0];
        } else {
            out[0] = up[0] + mid[0] + down[0] + up[1] + mid[1] + down[1];

            if (cols > 2) {
                int c = 1;
                int remaining = cols - 2;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vint32m1_t u0 = __riscv_vle32_v_i32m1((const int32_t *)(up + c - 1), vl);
                    vint32m1_t u1 = __riscv_vle32_v_i32m1((const int32_t *)(up + c), vl);
                    vint32m1_t u2 = __riscv_vle32_v_i32m1((const int32_t *)(up + c + 1), vl);

                    vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
                    vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
                    vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);

                    vint32m1_t d0 = __riscv_vle32_v_i32m1((const int32_t *)(down + c - 1), vl);
                    vint32m1_t d1 = __riscv_vle32_v_i32m1((const int32_t *)(down + c), vl);
                    vint32m1_t d2 = __riscv_vle32_v_i32m1((const int32_t *)(down + c + 1), vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(u0, u1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, u2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, d0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, d1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, d2, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(out + c), sum, vl);

                    c += (int)vl;
                    remaining -= (int)vl;
                }
            }

            out[cols - 1] = up[cols - 2] + mid[cols - 2] + down[cols - 2]
                          + up[cols - 1] + mid[cols - 1] + down[cols - 1];
        }

        if (r < rows - 2) {
            int *reuse = up;
            up = mid;
            mid = down;
            down = reuse;

            const int *src_next = src + (r + 2) * cols;
            for (int c = 0; c < cols; ++c) {
                int x = src_next[c];
                down[c] = (x >= 2 && x <= max_value && !is_composite[x]) ? x : 0;
            }
        }
    }

    {
        int *out = dst + (rows - 1) * cols;
        if (cols == 1) {
            out[0] = mid[0] + down[0];
        } else {
            out[0] = mid[0] + down[0] + mid[1] + down[1];

            if (cols > 2) {
                int c = 1;
                int remaining = cols - 2;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
                    vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
                    vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);

                    vint32m1_t d0 = __riscv_vle32_v_i32m1((const int32_t *)(down + c - 1), vl);
                    vint32m1_t d1 = __riscv_vle32_v_i32m1((const int32_t *)(down + c), vl);
                    vint32m1_t d2 = __riscv_vle32_v_i32m1((const int32_t *)(down + c + 1), vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(m0, m1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, d0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, d1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, d2, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(out + c), sum, vl);

                    c += (int)vl;
                    remaining -= (int)vl;
                }
            }

            out[cols - 1] = mid[cols - 2] + down[cols - 2] + mid[cols - 1] + down[cols - 1];
        }
    }
}
