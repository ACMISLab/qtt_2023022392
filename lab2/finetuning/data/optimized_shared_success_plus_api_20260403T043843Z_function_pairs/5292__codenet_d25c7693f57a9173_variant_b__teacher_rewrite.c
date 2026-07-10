/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5292
 * Dataset record id: teacher::codenet_d25c7693f57a9173_variant_b::grounded_direct_v1
 * sample_id: codenet_d25c7693f57a9173_variant_b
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
void prime_neighborhood_count(const int *matrix, int rows, int cols, int *out_counts) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int count = 0;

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

                    int x = matrix[rr * cols + cc];
                    int is_prime = 1;

                    if (x <= 1) {
                        is_prime = 0;
                    } else if (x == 2) {
                        is_prime = 1;
                    } else if ((x & 1) == 0) {
                        is_prime = 0;
                    } else {
                        for (int d = 3; d <= x / d; d += 2) {
                            if (x % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    count += is_prime;
                }
            }

            out_counts[r * cols + c] = count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighborhood_count(const int *matrix, int rows, int cols, int *out_counts)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int prev_flags[cols];
    int cur_flags[cols];
    int next_flags[cols];

    for (int c = 0; c < cols; ++c) {
        prev_flags[c] = 0;
    }

    {
        const int *row = matrix;
        for (int c = 0; c < cols; ++c) {
            int x = row[c];
            int is_prime = 1;
            if (x <= 1) {
                is_prime = 0;
            } else if (x == 2) {
                is_prime = 1;
            } else if ((x & 1) == 0) {
                is_prime = 0;
            } else {
                for (int d = 3; d <= x / d; d += 2) {
                    if (x % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
            cur_flags[c] = is_prime;
        }
    }

    if (rows > 1) {
        const int *row = matrix + cols;
        for (int c = 0; c < cols; ++c) {
            int x = row[c];
            int is_prime = 1;
            if (x <= 1) {
                is_prime = 0;
            } else if (x == 2) {
                is_prime = 1;
            } else if ((x & 1) == 0) {
                is_prime = 0;
            } else {
                for (int d = 3; d <= x / d; d += 2) {
                    if (x % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
            next_flags[c] = is_prime;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next_flags[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        if (cols >= 1) {
            int count = cur_flags[0];
            if (cols > 1) {
                count += cur_flags[1];
            }
            if (r > 0) {
                count += prev_flags[0];
                if (cols > 1) {
                    count += prev_flags[1];
                }
            }
            if (r + 1 < rows) {
                count += next_flags[0];
                if (cols > 1) {
                    count += next_flags[1];
                }
            }
            out_counts[row_base] = count;
        }

        int c = 1;
        int inner_end = cols - 1;
        for (; c < inner_end;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t v0l = __riscv_vle32_v_i32m1(cur_flags + c - 1, vl);
            vint32m1_t v0m = __riscv_vle32_v_i32m1(cur_flags + c, vl);
            vint32m1_t v0r = __riscv_vle32_v_i32m1(cur_flags + c + 1, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v0l, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v0m, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v0r, vl);

            if (r > 0) {
                vint32m1_t v1l = __riscv_vle32_v_i32m1(prev_flags + c - 1, vl);
                vint32m1_t v1m = __riscv_vle32_v_i32m1(prev_flags + c, vl);
                vint32m1_t v1r = __riscv_vle32_v_i32m1(prev_flags + c + 1, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v1l, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v1m, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v1r, vl);
            }

            if (r + 1 < rows) {
                vint32m1_t v2l = __riscv_vle32_v_i32m1(next_flags + c - 1, vl);
                vint32m1_t v2m = __riscv_vle32_v_i32m1(next_flags + c, vl);
                vint32m1_t v2r = __riscv_vle32_v_i32m1(next_flags + c + 1, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v2l, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v2m, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v2r, vl);
            }

            __riscv_vse32_v_i32m1(out_counts + row_base + c, vacc, vl);
            c += (int)vl;
        }

        if (cols > 1) {
            int last = cols - 1;
            int count = cur_flags[last];
            count += cur_flags[last - 1];
            if (r > 0) {
                count += prev_flags[last];
                count += prev_flags[last - 1];
            }
            if (r + 1 < rows) {
                count += next_flags[last];
                count += next_flags[last - 1];
            }
            out_counts[row_base + last] = count;
        }

        if (r + 1 >= rows) {
            break;
        }

        for (int cc = 0; cc < cols; ++cc) {
            prev_flags[cc] = cur_flags[cc];
            cur_flags[cc] = next_flags[cc];
        }

        int rr = r + 2;
        if (rr < rows) {
            const int *row = matrix + rr * cols;
            for (int cc = 0; cc < cols; ++cc) {
                int x = row[cc];
                int is_prime = 1;
                if (x <= 1) {
                    is_prime = 0;
                } else if (x == 2) {
                    is_prime = 1;
                } else if ((x & 1) == 0) {
                    is_prime = 0;
                } else {
                    for (int d = 3; d <= x / d; d += 2) {
                        if (x % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
                next_flags[cc] = is_prime;
            }
        } else {
            for (int cc = 0; cc < cols; ++cc) {
                next_flags[cc] = 0;
            }
        }
    }
}
