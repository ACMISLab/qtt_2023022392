/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6583
 * Dataset record id: teacher::codenet_1891b615490695d7_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1891b615490695d7_variant_b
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
int block_prime_neighborhood_sum(const int *matrix, int rows, int cols, int *out) {
    int prime_count = 0;

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int n = matrix[r * cols + c];
                    int is_prime = 1;

                    if (n < 2) {
                        is_prime = 0;
                    } else if (n % 2 == 0) {
                        is_prime = (n == 2);
                    } else {
                        for (int d = 3; d <= n / d; d += 2) {
                            if (n % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    int sum = 0;
                    if (is_prime) {
                        for (int rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < 0 || rr >= rows) continue;
                            for (int cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc < 0 || cc >= cols) continue;
                                sum += matrix[rr * cols + cc];
                            }
                        }
                        prime_count++;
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
int block_prime_neighborhood_sum(const int *matrix, int rows, int cols, int *out)
{
    int prime_count_edges = 0;

    if (rows <= 0 || cols <= 0) return 0;

    if (rows < 3 || cols < 3) {
        int prime_count = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int n = matrix[r * cols + c];
                int is_prime = 1;
                if (n < 2) {
                    is_prime = 0;
                } else if (n % 2 == 0) {
                    is_prime = (n == 2);
                } else {
                    for (int d = 3; d <= n / d; d += 2) {
                        if (n % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }

                int sum = 0;
                if (is_prime) {
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) continue;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) continue;
                            sum += matrix[rr * cols + cc];
                        }
                    }
                    prime_count++;
                }
                out[r * cols + c] = sum;
            }
        }
        return prime_count;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vcount_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    // Top row (r = 0) scalar (edge row).
    {
        const int r = 0;
        for (int c = 0; c < cols; ++c) {
            int n = matrix[r * cols + c];
            int is_prime = 1;
            if (n < 2) {
                is_prime = 0;
            } else if (n % 2 == 0) {
                is_prime = (n == 2);
            } else {
                for (int d = 3; d <= n / d; d += 2) {
                    if (n % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            int sum = 0;
            if (is_prime) {
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) continue;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) continue;
                        sum += matrix[rr * cols + cc];
                    }
                }
                prime_count_edges++;
            }
            out[r * cols + c] = sum;
        }
    }

    // Middle rows.
    for (int r = 1; r < rows - 1; ++r) {
        const int *rowm1 = matrix + (r - 1) * cols;
        const int *row0 = matrix + r * cols;
        const int *rowp1 = matrix + (r + 1) * cols;
        int *outrow = out + r * cols;

        // Left edge column (c = 0) scalar.
        {
            const int c = 0;
            int n = row0[c];
            int is_prime = 1;
            if (n < 2) {
                is_prime = 0;
            } else if (n % 2 == 0) {
                is_prime = (n == 2);
            } else {
                for (int d = 3; d <= n / d; d += 2) {
                    if (n % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            int sum = 0;
            if (is_prime) {
                sum += rowm1[0] + rowm1[1];
                sum += row0[0] + row0[1];
                sum += rowp1[0] + rowp1[1];
                prime_count_edges++;
            }
            outrow[0] = sum;
        }

        // Interior columns vectorized (1 .. cols-2).
        int c = 1;
        while (c < cols - 1) {
            size_t rem = (size_t)((cols - 1) - c);
            size_t vl = __riscv_vsetvl_e32m1(rem);

            int flags[vl];
            for (size_t i = 0; i < vl; ++i) {
                int n = row0[c + (int)i];
                int is_prime = 1;
                if (n < 2) {
                    is_prime = 0;
                } else if (n % 2 == 0) {
                    is_prime = (n == 2);
                } else {
                    for (int d = 3; d <= n / d; d += 2) {
                        if (n % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
                flags[i] = is_prime;
            }

            const vint32m1_t vflags = __riscv_vle32_v_i32m1((const int32_t *)flags, vl);
            vcount_acc = __riscv_vadd_vv_i32m1(vcount_acc, vflags, vl);

            const vint32m1_t rm1_l = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + c - 1), vl);
            const vint32m1_t rm1_c = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + c), vl);
            const vint32m1_t rm1_r = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + c + 1), vl);
            const vint32m1_t r0_l = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c - 1), vl);
            const vint32m1_t r0_c = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            const vint32m1_t r0_r = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            const vint32m1_t rp1_l = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c - 1), vl);
            const vint32m1_t rp1_c = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c), vl);
            const vint32m1_t rp1_r = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c + 1), vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(rm1_l, rm1_c, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, rm1_r, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, r0_l, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, r0_c, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, r0_r, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, rp1_l, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, rp1_c, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, rp1_r, vl);

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(outrow + c), vzero, vl);
            const vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vflags, 0, vl);
            __riscv_vse32_v_i32m1_m(mprime, (int32_t *)(outrow + c), vsum, vl);

            c += (int)vl;
        }

        // Right edge column (c = cols-1) scalar.
        {
            const int cedge = cols - 1;
            int n = row0[cedge];
            int is_prime = 1;
            if (n < 2) {
                is_prime = 0;
            } else if (n % 2 == 0) {
                is_prime = (n == 2);
            } else {
                for (int d = 3; d <= n / d; d += 2) {
                    if (n % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            int sum = 0;
            if (is_prime) {
                sum += rowm1[cedge - 1] + rowm1[cedge];
                sum += row0[cedge - 1] + row0[cedge];
                sum += rowp1[cedge - 1] + rowp1[cedge];
                prime_count_edges++;
            }
            outrow[cedge] = sum;
        }
    }

    // Bottom row (r = rows-1) scalar (edge row).
    {
        const int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int n = matrix[r * cols + c];
            int is_prime = 1;
            if (n < 2) {
                is_prime = 0;
            } else if (n % 2 == 0) {
                is_prime = (n == 2);
            } else {
                for (int d = 3; d <= n / d; d += 2) {
                    if (n % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            int sum = 0;
            if (is_prime) {
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) continue;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) continue;
                        sum += matrix[rr * cols + cc];
                    }
                }
                prime_count_edges++;
            }
            out[r * cols + c] = sum;
        }
    }

    const vint32m1_t vcount_sum =
        __riscv_vredsum_vs_i32m1_i32m1(vcount_acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    const int prime_count_vec = __riscv_vmv_x_s_i32m1_i32(vcount_sum);
    return prime_count_edges + prime_count_vec;
}
