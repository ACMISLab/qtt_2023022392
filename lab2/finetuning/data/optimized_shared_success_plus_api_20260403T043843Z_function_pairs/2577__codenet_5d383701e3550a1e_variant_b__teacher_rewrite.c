/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2577
 * Dataset record id: teacher::codenet_5d383701e3550a1e_variant_b::grounded_direct_v1
 * sample_id: codenet_5d383701e3550a1e_variant_b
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
int accumulate_prime_neighbors(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int total = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *row_ptr = src + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = row_ptr[cc];
                    int is_prime = (v >= 2);
                    for (int d = 2; is_prime && d <= v / d; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                        }
                    }

                    if (is_prime) {
                        total += v;
                    }
                }
            }

            dst[r * cols + c] = total;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_prime_neighbors(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    size_t ucols = (size_t)cols;
    if (ucols > (SIZE_MAX / (3u * sizeof(int)))) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int total = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const int *row_ptr = src + (size_t)rr * (size_t)cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int v = row_ptr[cc];
                        int is_prime = (v >= 2);
                        for (int d = 2; is_prime && d <= v / d; ++d) {
                            if (v % d == 0) {
                                is_prime = 0;
                            }
                        }
                        if (is_prime) {
                            total += v;
                        }
                    }
                }
                dst[(size_t)r * (size_t)cols + (size_t)c] = total;
            }
        }
        return 0;
    }

    int *prime_rows = (int *)malloc(3u * ucols * sizeof(int));
    if (prime_rows == 0) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int total = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const int *row_ptr = src + (size_t)rr * (size_t)cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int v = row_ptr[cc];
                        int is_prime = (v >= 2);
                        for (int d = 2; is_prime && d <= v / d; ++d) {
                            if (v % d == 0) {
                                is_prime = 0;
                            }
                        }
                        if (is_prime) {
                            total += v;
                        }
                    }
                }
                dst[(size_t)r * (size_t)cols + (size_t)c] = total;
            }
        }
        return 0;
    }

    int *p_prev = prime_rows;
    int *p_curr = prime_rows + ucols;
    int *p_next = prime_rows + 2u * ucols;

    for (int c = 0; c < cols; ++c) {
        int v = src[c];
        int is_prime = 0;
        if (v >= 2) {
            if (v == 2) {
                is_prime = 1;
            } else if ((v & 1) == 0) {
                is_prime = 0;
            } else {
                is_prime = 1;
                for (int d = 3; d <= v / d; d += 2) {
                    if (v % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
        }
        p_prev[c] = is_prime ? v : 0;
    }

    if (rows > 1) {
        const int *row_ptr = src + (size_t)cols;
        for (int c = 0; c < cols; ++c) {
            int v = row_ptr[c];
            int is_prime = 0;
            if (v >= 2) {
                if (v == 2) {
                    is_prime = 1;
                } else if ((v & 1) == 0) {
                    is_prime = 0;
                } else {
                    is_prime = 1;
                    for (int d = 3; d <= v / d; d += 2) {
                        if (v % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
            }
            p_curr[c] = is_prime ? v : 0;
        }
    }

    if (rows == 1) {
        for (int c = 0; c < cols; ++c) {
            int total = p_prev[c];
            if (c > 0) {
                total += p_prev[c - 1];
            }
            if (c + 1 < cols) {
                total += p_prev[c + 1];
            }
            dst[c] = total;
        }
        free(prime_rows);
        return 0;
    }

    for (int c = 0; c < cols; ++c) {
        int total = p_prev[c] + p_curr[c];
        if (c > 0) {
            total += p_prev[c - 1] + p_curr[c - 1];
        }
        if (c + 1 < cols) {
            total += p_prev[c + 1] + p_curr[c + 1];
        }
        dst[c] = total;
    }

    if (rows == 2) {
        int *out_row = dst + (size_t)cols;
        for (int c = 0; c < cols; ++c) {
            int total = p_prev[c] + p_curr[c];
            if (c > 0) {
                total += p_prev[c - 1] + p_curr[c - 1];
            }
            if (c + 1 < cols) {
                total += p_prev[c + 1] + p_curr[c + 1];
            }
            out_row[c] = total;
        }
        free(prime_rows);
        return 0;
    }

    const int *row_ptr = src + 2u * (size_t)cols;
    for (int c = 0; c < cols; ++c) {
        int v = row_ptr[c];
        int is_prime = 0;
        if (v >= 2) {
            if (v == 2) {
                is_prime = 1;
            } else if ((v & 1) == 0) {
                is_prime = 0;
            } else {
                is_prime = 1;
                for (int d = 3; d <= v / d; d += 2) {
                    if (v % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
        }
        p_next[c] = is_prime ? v : 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int *out_row = dst + (size_t)r * (size_t)cols;

        if (cols >= 1) {
            int total = p_prev[0] + p_curr[0] + p_next[0];
            if (cols > 1) {
                total += p_prev[1] + p_curr[1] + p_next[1];
            }
            out_row[0] = total;
        }

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                const int *pp = p_prev + (c - 1);
                const int *pc = p_curr + (c - 1);
                const int *pn = p_next + (c - 1);

                vint32m1_t v00 = __riscv_vle32_v_i32m1(pp, vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1(pp + 1, vl);
                vint32m1_t v02 = __riscv_vle32_v_i32m1(pp + 2, vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1(pc, vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1(pc + 1, vl);
                vint32m1_t v12 = __riscv_vle32_v_i32m1(pc + 2, vl);
                vint32m1_t v20 = __riscv_vle32_v_i32m1(pn, vl);
                vint32m1_t v21 = __riscv_vle32_v_i32m1(pn + 1, vl);
                vint32m1_t v22 = __riscv_vle32_v_i32m1(pn + 2, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

                __riscv_vse32_v_i32m1(out_row + c, vsum, vl);
                c += (int)vl;
            }
        } else if (cols == 2) {
            out_row[1] = p_prev[0] + p_prev[1] + p_curr[0] + p_curr[1] + p_next[0] + p_next[1];
        }

        if (cols > 1) {
            int last = cols - 1;
            int total = p_prev[last] + p_curr[last] + p_next[last];
            total += p_prev[last - 1] + p_curr[last - 1] + p_next[last - 1];
            out_row[last] = total;
        }

        int *tmp = p_prev;
        p_prev = p_curr;
        p_curr = p_next;
        p_next = tmp;

        int next_row = r + 2;
        if (next_row < rows) {
            const int *next_ptr = src + (size_t)next_row * (size_t)cols;
            for (int c2 = 0; c2 < cols; ++c2) {
                int v = next_ptr[c2];
                int is_prime = 0;
                if (v >= 2) {
                    if (v == 2) {
                        is_prime = 1;
                    } else if ((v & 1) == 0) {
                        is_prime = 0;
                    } else {
                        is_prime = 1;
                        for (int d = 3; d <= v / d; d += 2) {
                            if (v % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }
                }
                p_next[c2] = is_prime ? v : 0;
            }
        }
    }

    int *out_last = dst + (size_t)(rows - 1) * (size_t)cols;
    for (int c = 0; c < cols; ++c) {
        int total = p_prev[c] + p_curr[c];
        if (c > 0) {
            total += p_prev[c - 1] + p_curr[c - 1];
        }
        if (c + 1 < cols) {
            total += p_prev[c + 1] + p_curr[c + 1];
        }
        out_last[c] = total;
    }

    free(prime_rows);
    return 0;
}
