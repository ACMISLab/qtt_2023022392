/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7072
 * Dataset record id: teacher::codenet_c2290dfe7b6637a5_variant_b::grounded_direct_v1
 * sample_id: codenet_c2290dfe7b6637a5_variant_b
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
void blocked_prime_rank_filter(const int *input, int rows, int cols, int input_stride,
                               const unsigned char *is_composite, int max_value,
                               int *prime_rank, int *output, int output_stride) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (max_value < 1) {
        for (int r = 0; r < rows; ++r) {
            int *out_row = output + r * output_stride;
            for (int c = 0; c < cols; ++c) {
                out_row[c] = 0;
            }
        }
        return;
    }

    int count = 0;
    prime_rank[0] = 0;
    for (int k = 1; k <= max_value; ++k) {
        if (is_composite[k] == 0) {
            ++count;
        }
        prime_rank[k] = count;
    }

    for (int br = 0; br < rows; br += 3) {
        int r_end = br + 3;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int *out_row = output + r * output_stride;

                for (int c = bc; c < c_end; ++c) {
                    int acc = 0;
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);

                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *nbr_row = input + rr * input_stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            int v = nbr_row[cc];
                            if (v < 1) {
                                continue;
                            }
                            if (v > max_value) {
                                v = max_value;
                            }
                            acc += prime_rank[v];
                        }
                    }

                    out_row[c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_prime_rank_filter(const int *input, int rows, int cols, int input_stride, const unsigned char *is_composite, int max_value, int *prime_rank, int *output, int output_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (max_value < 1) {
        for (int r = 0; r < rows; ++r) {
            int *out_row = output + r * output_stride;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(out_row + c, vz, vl);
                c += (int)vl;
            }
        }
        return;
    }

    int count = 0;
    prime_rank[0] = 0;
    for (int k = 1; k <= max_value; ++k) {
        if (is_composite[k] == 0) {
            ++count;
        }
        prime_rank[k] = count;
    }

    int row_prev[cols];
    int row_cur[cols];
    int row_next[cols];

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
        const int has_prev = (r0 < r);
        const int has_next = (r1 > r);

        if (has_prev) {
            const int *in_prev = input + r0 * input_stride;
            for (int c = 0; c < cols; ++c) {
                int v = in_prev[c];
                if (v < 1) {
                    row_prev[c] = 0;
                } else {
                    if (v > max_value) v = max_value;
                    row_prev[c] = prime_rank[v];
                }
            }
        }

        {
            const int *in_cur = input + r * input_stride;
            for (int c = 0; c < cols; ++c) {
                int v = in_cur[c];
                if (v < 1) {
                    row_cur[c] = 0;
                } else {
                    if (v > max_value) v = max_value;
                    row_cur[c] = prime_rank[v];
                }
            }
        }

        if (has_next) {
            const int *in_next = input + r1 * input_stride;
            for (int c = 0; c < cols; ++c) {
                int v = in_next[c];
                if (v < 1) {
                    row_next[c] = 0;
                } else {
                    if (v > max_value) v = max_value;
                    row_next[c] = prime_rank[v];
                }
            }
        }

        const int *buf0 = has_prev ? row_prev : row_cur;
        const int *buf1 = row_cur;
        const int *buf2 = has_next ? row_next : row_cur;

        int *out_row = output + r * output_stride;

        if (cols == 1) {
            int acc = 0;
            if (has_prev && has_next) {
                acc += buf0[0] + buf1[0] + buf2[0];
            } else if (has_prev) {
                acc += buf0[0] + buf1[0];
            } else if (has_next) {
                acc += buf1[0] + buf2[0];
            } else {
                acc += buf1[0];
            }
            out_row[0] = acc;
            continue;
        }

        {
            int acc0 = buf1[0] + buf1[1];
            if (has_prev) acc0 += buf0[0] + buf0[1];
            if (has_next) acc0 += buf2[0] + buf2[1];
            out_row[0] = acc0;
        }

        if (cols > 2) {
            int c = 1;
            if (has_prev && has_next) {
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    vint32m1_t v0l = __riscv_vle32_v_i32m1(buf0 + c - 1, vl);
                    vint32m1_t v0m = __riscv_vle32_v_i32m1(buf0 + c, vl);
                    vint32m1_t v0r = __riscv_vle32_v_i32m1(buf0 + c + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v0l, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v0m, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v0r, vl);

                    vint32m1_t v1l = __riscv_vle32_v_i32m1(buf1 + c - 1, vl);
                    vint32m1_t v1m = __riscv_vle32_v_i32m1(buf1 + c, vl);
                    vint32m1_t v1r = __riscv_vle32_v_i32m1(buf1 + c + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1l, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1m, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1r, vl);

                    vint32m1_t v2l = __riscv_vle32_v_i32m1(buf2 + c - 1, vl);
                    vint32m1_t v2m = __riscv_vle32_v_i32m1(buf2 + c, vl);
                    vint32m1_t v2r = __riscv_vle32_v_i32m1(buf2 + c + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v2l, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v2m, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v2r, vl);

                    __riscv_vse32_v_i32m1(out_row + c, vsum, vl);
                    c += (int)vl;
                }
            } else if (has_prev) {
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    vint32m1_t v0l = __riscv_vle32_v_i32m1(buf0 + c - 1, vl);
                    vint32m1_t v0m = __riscv_vle32_v_i32m1(buf0 + c, vl);
                    vint32m1_t v0r = __riscv_vle32_v_i32m1(buf0 + c + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v0l, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v0m, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v0r, vl);

                    vint32m1_t v1l = __riscv_vle32_v_i32m1(buf1 + c - 1, vl);
                    vint32m1_t v1m = __riscv_vle32_v_i32m1(buf1 + c, vl);
                    vint32m1_t v1r = __riscv_vle32_v_i32m1(buf1 + c + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1l, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1m, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1r, vl);

                    __riscv_vse32_v_i32m1(out_row + c, vsum, vl);
                    c += (int)vl;
                }
            } else if (has_next) {
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    vint32m1_t v1l = __riscv_vle32_v_i32m1(buf1 + c - 1, vl);
                    vint32m1_t v1m = __riscv_vle32_v_i32m1(buf1 + c, vl);
                    vint32m1_t v1r = __riscv_vle32_v_i32m1(buf1 + c + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1l, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1m, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1r, vl);

                    vint32m1_t v2l = __riscv_vle32_v_i32m1(buf2 + c - 1, vl);
                    vint32m1_t v2m = __riscv_vle32_v_i32m1(buf2 + c, vl);
                    vint32m1_t v2r = __riscv_vle32_v_i32m1(buf2 + c + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v2l, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v2m, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v2r, vl);

                    __riscv_vse32_v_i32m1(out_row + c, vsum, vl);
                    c += (int)vl;
                }
            } else {
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    vint32m1_t v1l = __riscv_vle32_v_i32m1(buf1 + c - 1, vl);
                    vint32m1_t v1m = __riscv_vle32_v_i32m1(buf1 + c, vl);
                    vint32m1_t v1r = __riscv_vle32_v_i32m1(buf1 + c + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1l, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1m, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v1r, vl);

                    __riscv_vse32_v_i32m1(out_row + c, vsum, vl);
                    c += (int)vl;
                }
            }
        }

        {
            int c = cols - 1;
            int acc1 = buf1[c - 1] + buf1[c];
            if (has_prev) acc1 += buf0[c - 1] + buf0[c];
            if (has_next) acc1 += buf2[c - 1] + buf2[c];
            out_row[c] = acc1;
        }
    }
}
