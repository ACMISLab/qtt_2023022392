/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0587
 * Dataset record id: teacher::codenet_22642ccd542aec75_variant_b::minimal_main_loop_v1
 * sample_id: codenet_22642ccd542aec75_variant_b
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
void neighborhood_prime_sum(const int *matrix, int rows, int cols, int *result) {
    if (!matrix || !result || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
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
                    int is_prime = (v >= 2);

                    for (int d = 2; is_prime && d <= v / d; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                        }
                    }

                    if (is_prime) {
                        sum += v;
                    }
                }
            }

            result[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_prime_sum(const int *matrix, int rows, int cols, int *result)
{
    if (!matrix || !result || rows <= 0 || cols <= 0) {
        return;
    }

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *prev = buf0;
    int *curr = buf1;
    int *next = buf2;

    for (int c = 0; c < cols; ++c) {
        prev[c] = 0;
    }

    {
        const int *src = matrix;
        for (int c = 0; c < cols; ++c) {
            int v = src[c];
            int is_prime = (v >= 2);
            if (is_prime) {
                if ((v & 1) == 0) {
                    is_prime = (v == 2);
                } else if (v % 3 == 0) {
                    is_prime = (v == 3);
                } else {
                    for (int d = 5; d <= v / d; d += 6) {
                        if ((v % d) == 0 || (v % (d + 2)) == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
            }
            curr[c] = is_prime ? v : 0;
        }
    }

    if (rows > 1) {
        const int *src = matrix + cols;
        for (int c = 0; c < cols; ++c) {
            int v = src[c];
            int is_prime = (v >= 2);
            if (is_prime) {
                if ((v & 1) == 0) {
                    is_prime = (v == 2);
                } else if (v % 3 == 0) {
                    is_prime = (v == 3);
                } else {
                    for (int d = 5; d <= v / d; d += 6) {
                        if ((v % d) == 0 || (v % (d + 2)) == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
            }
            next[c] = is_prime ? v : 0;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *row_out = result + r * cols;

        if (cols == 1) {
            int sum = curr[0];
            if (r > 0) {
                sum += prev[0];
            }
            if (r + 1 < rows) {
                sum += next[0];
            }
            row_out[0] = sum;
        } else {
            int sum0 = curr[0] + curr[1];
            if (r > 0) {
                sum0 += prev[0] + prev[1];
            }
            if (r + 1 < rows) {
                sum0 += next[0] + next[1];
            }
            row_out[0] = sum0;

            int c = 1;
            int remaining = cols - 2;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

                if (r > 0) {
                    vint32m1_t pl = __riscv_vle32_v_i32m1(prev + (c - 1), vl);
                    vint32m1_t pm = __riscv_vle32_v_i32m1(prev + c, vl);
                    vint32m1_t pr = __riscv_vle32_v_i32m1(prev + (c + 1), vl);
                    vint32m1_t ps = __riscv_vadd_vv_i32m1(pl, pm, vl);
                    ps = __riscv_vadd_vv_i32m1(ps, pr, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, ps, vl);
                }

                {
                    vint32m1_t cl = __riscv_vle32_v_i32m1(curr + (c - 1), vl);
                    vint32m1_t cm = __riscv_vle32_v_i32m1(curr + c, vl);
                    vint32m1_t cr = __riscv_vle32_v_i32m1(curr + (c + 1), vl);
                    vint32m1_t cs = __riscv_vadd_vv_i32m1(cl, cm, vl);
                    cs = __riscv_vadd_vv_i32m1(cs, cr, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, cs, vl);
                }

                if (r + 1 < rows) {
                    vint32m1_t nl = __riscv_vle32_v_i32m1(next + (c - 1), vl);
                    vint32m1_t nm = __riscv_vle32_v_i32m1(next + c, vl);
                    vint32m1_t nr = __riscv_vle32_v_i32m1(next + (c + 1), vl);
                    vint32m1_t ns = __riscv_vadd_vv_i32m1(nl, nm, vl);
                    ns = __riscv_vadd_vv_i32m1(ns, nr, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, ns, vl);
                }

                __riscv_vse32_v_i32m1(row_out + c, acc, vl);
                c += (int)vl;
                remaining -= (int)vl;
            }

            int last = cols - 1;
            int sum_last = curr[last - 1] + curr[last];
            if (r > 0) {
                sum_last += prev[last - 1] + prev[last];
            }
            if (r + 1 < rows) {
                sum_last += next[last - 1] + next[last];
            }
            row_out[last] = sum_last;
        }

        if (r + 1 < rows) {
            int *old_prev = prev;
            prev = curr;
            curr = next;
            next = old_prev;

            if (r + 2 < rows) {
                const int *src = matrix + (r + 2) * cols;
                for (int c = 0; c < cols; ++c) {
                    int v = src[c];
                    int is_prime = (v >= 2);
                    if (is_prime) {
                        if ((v & 1) == 0) {
                            is_prime = (v == 2);
                        } else if (v % 3 == 0) {
                            is_prime = (v == 3);
                        } else {
                            for (int d = 5; d <= v / d; d += 6) {
                                if ((v % d) == 0 || (v % (d + 2)) == 0) {
                                    is_prime = 0;
                                    break;
                                }
                            }
                        }
                    }
                    next[c] = is_prime ? v : 0;
                }
            } else {
                for (int c = 0; c < cols; ++c) {
                    next[c] = 0;
                }
            }
        }
    }
}
