/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4668
 * Dataset record id: teacher::codenet_b4cb9bb66e06f4f3_variant_b::grounded_direct_v1
 * sample_id: codenet_b4cb9bb66e06f4f3_variant_b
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
void prime_neighborhood_sum(const int *matrix, int rows, int cols, int *out) {
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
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

                    int x = matrix[rr * cols + cc];
                    if (x >= 2) {
                        int is_prime = 1;
                        for (int d = 2; d * d <= x; ++d) {
                            if (x % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                        if (is_prime) {
                            sum += x;
                        }
                    }
                }
            }

            out[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighborhood_sum(const int *matrix, int rows, int cols, int *out)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if ((const int *)out == matrix) {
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
                        int x = matrix[rr * cols + cc];
                        if (x >= 2) {
                            int is_prime = 1;
                            if (x > 2 && (x & 1) == 0) {
                                is_prime = 0;
                            } else {
                                for (int d = 3; d * d <= x; d += 2) {
                                    if (x % d == 0) {
                                        is_prime = 0;
                                        break;
                                    }
                                }
                            }
                            if (is_prime) {
                                sum += x;
                            }
                        }
                    }
                }
                out[r * cols + c] = sum;
            }
        }
        return;
    }

    size_t ncols = (size_t)cols;
    if (ncols > (SIZE_MAX / (3u * sizeof(int)))) {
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
                        int x = matrix[rr * cols + cc];
                        if (x >= 2) {
                            int is_prime = 1;
                            if (x > 2 && (x & 1) == 0) {
                                is_prime = 0;
                            } else {
                                for (int d = 3; d * d <= x; d += 2) {
                                    if (x % d == 0) {
                                        is_prime = 0;
                                        break;
                                    }
                                }
                            }
                            if (is_prime) {
                                sum += x;
                            }
                        }
                    }
                }
                out[r * cols + c] = sum;
            }
        }
        return;
    }

    int *buf = (int *)malloc(ncols * 3u * sizeof(int));
    if (!buf) {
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
                        int x = matrix[rr * cols + cc];
                        if (x >= 2) {
                            int is_prime = 1;
                            if (x > 2 && (x & 1) == 0) {
                                is_prime = 0;
                            } else {
                                for (int d = 3; d * d <= x; d += 2) {
                                    if (x % d == 0) {
                                        is_prime = 0;
                                        break;
                                    }
                                }
                            }
                            if (is_prime) {
                                sum += x;
                            }
                        }
                    }
                }
                out[r * cols + c] = sum;
            }
        }
        return;
    }

    int *prev = buf;
    int *curr = buf + ncols;
    int *next = buf + 2u * ncols;

    for (size_t c = 0; c < ncols;) {
        size_t vl = __riscv_vsetvl_e32m1(ncols - c);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prev + c), vz, vl);
        c += vl;
    }

    {
        const int *row_ptr = matrix;
        for (size_t c = 0; c < ncols; ++c) {
            int x = row_ptr[c];
            int val = 0;
            if (x >= 2) {
                int is_prime = 1;
                if (x > 2 && (x & 1) == 0) {
                    is_prime = 0;
                } else {
                    for (int d = 3; d * d <= x; d += 2) {
                        if (x % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
                if (is_prime) {
                    val = x;
                }
            }
            curr[c] = val;
        }
    }

    if (rows > 1) {
        const int *row_ptr = matrix + cols;
        for (size_t c = 0; c < ncols; ++c) {
            int x = row_ptr[c];
            int val = 0;
            if (x >= 2) {
                int is_prime = 1;
                if (x > 2 && (x & 1) == 0) {
                    is_prime = 0;
                } else {
                    for (int d = 3; d * d <= x; d += 2) {
                        if (x % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
                if (is_prime) {
                    val = x;
                }
            }
            next[c] = val;
        }
    } else {
        for (size_t c = 0; c < ncols;) {
            size_t vl = __riscv_vsetvl_e32m1(ncols - c);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(next + c), vz, vl);
            c += vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + (size_t)r * (size_t)cols;

        if (cols == 1) {
            out_row[0] = prev[0] + curr[0] + next[0];
        } else {
            out_row[0] = (prev[0] + curr[0] + next[0]) + (prev[1] + curr[1] + next[1]);

            int last = cols - 1;
            out_row[last] = (prev[last] + curr[last] + next[last]) +
                            (prev[last - 1] + curr[last - 1] + next[last - 1]);

            int c = 1;
            while (c < last) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(last - c));

                vint32m1_t vpl = __riscv_vle32_v_i32m1((const int32_t *)(prev + c - 1), vl);
                vint32m1_t vpm = __riscv_vle32_v_i32m1((const int32_t *)(prev + c), vl);
                vint32m1_t vpr = __riscv_vle32_v_i32m1((const int32_t *)(prev + c + 1), vl);
                vint32m1_t vps = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vpl, vpm, vl), vpr, vl);

                vint32m1_t vcl = __riscv_vle32_v_i32m1((const int32_t *)(curr + c - 1), vl);
                vint32m1_t vcm = __riscv_vle32_v_i32m1((const int32_t *)(curr + c), vl);
                vint32m1_t vcr = __riscv_vle32_v_i32m1((const int32_t *)(curr + c + 1), vl);
                vint32m1_t vcs = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vcl, vcm, vl), vcr, vl);

                vint32m1_t vnl = __riscv_vle32_v_i32m1((const int32_t *)(next + c - 1), vl);
                vint32m1_t vnm = __riscv_vle32_v_i32m1((const int32_t *)(next + c), vl);
                vint32m1_t vnr = __riscv_vle32_v_i32m1((const int32_t *)(next + c + 1), vl);
                vint32m1_t vns = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vnl, vnm, vl), vnr, vl);

                vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vps, vcs, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vtmp, vns, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vout, vl);

                c += (int)vl;
            }
        }

        int *tmp = prev;
        prev = curr;
        curr = next;
        next = tmp;

        int next_row = r + 2;
        if (next_row < rows) {
            const int *row_ptr = matrix + (size_t)next_row * (size_t)cols;
            for (size_t c = 0; c < ncols; ++c) {
                int x = row_ptr[c];
                int val = 0;
                if (x >= 2) {
                    int is_prime = 1;
                    if (x > 2 && (x & 1) == 0) {
                        is_prime = 0;
                    } else {
                        for (int d = 3; d * d <= x; d += 2) {
                            if (x % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }
                    if (is_prime) {
                        val = x;
                    }
                }
                next[c] = val;
            }
        } else {
            for (size_t c = 0; c < ncols;) {
                size_t vl = __riscv_vsetvl_e32m1(ncols - c);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(next + c), vz, vl);
                c += vl;
            }
        }
    }

    free(buf);
}
