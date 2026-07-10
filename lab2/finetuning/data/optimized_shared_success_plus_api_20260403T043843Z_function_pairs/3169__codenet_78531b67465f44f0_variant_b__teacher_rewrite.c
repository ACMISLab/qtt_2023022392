/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3169
 * Dataset record id: teacher::codenet_78531b67465f44f0_variant_b::grounded_direct_v1
 * sample_id: codenet_78531b67465f44f0_variant_b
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
int accumulate_prime_neighborhood_3x3(const int *matrix, int rows, int cols, int *out) {
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return 0;
    }

    int prime_cells = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            long long x = matrix[idx];
            if (x < 0) {
                x = -x;
            }

            int is_prime = 1;
            if (x <= 1) {
                is_prime = 0;
            } else if (x > 3) {
                if (x % 2 == 0 || x % 3 == 0) {
                    is_prime = 0;
                } else {
                    for (long long i = 5; i * i <= x; i += 6) {
                        if (x % i == 0 || x % (i + 2) == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
            }

            if (!is_prime) {
                out[idx] = 0;
                continue;
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += matrix[base + cc];
                }
            }

            out[idx] = sum;
            prime_cells++;
        }
    }

    return prime_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_prime_neighborhood_3x3(const int *matrix, int rows, int cols, int *out)
{
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return 0;
    }

    int prime_cells = 0;

    for (int r = 0; r < rows; ++r) {
        int row_up = (r > 0) ? (r - 1) : r;
        int row_dn = (r + 1 < rows) ? (r + 1) : r;
        int base_up = row_up * cols;
        int base_mid = r * cols;
        int base_dn = row_dn * cols;

        if (cols == 1) {
            int idx = base_mid;
            long long x = matrix[idx];
            if (x < 0) x = -x;

            int is_prime = 1;
            if (x <= 1) {
                is_prime = 0;
            } else if (x > 3) {
                if (x % 2 == 0 || x % 3 == 0) {
                    is_prime = 0;
                } else {
                    for (long long i = 5; i * i <= x; i += 6) {
                        if (x % i == 0 || x % (i + 2) == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
            }

            if (!is_prime) {
                out[idx] = 0;
            } else {
                out[idx] = matrix[base_up] + matrix[base_mid] + matrix[base_dn];
                prime_cells++;
            }
            continue;
        }

        {
            int c = 0;
            int idx = base_mid + c;
            long long x = matrix[idx];
            if (x < 0) x = -x;

            int is_prime = 1;
            if (x <= 1) {
                is_prime = 0;
            } else if (x > 3) {
                if (x % 2 == 0 || x % 3 == 0) {
                    is_prime = 0;
                } else {
                    for (long long i = 5; i * i <= x; i += 6) {
                        if (x % i == 0 || x % (i + 2) == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
            }

            if (!is_prime) {
                out[idx] = 0;
            } else {
                int sum = 0;
                sum += matrix[base_up + 0] + matrix[base_up + 1];
                sum += matrix[base_mid + 0] + matrix[base_mid + 1];
                sum += matrix[base_dn + 0] + matrix[base_dn + 1];
                out[idx] = sum;
                prime_cells++;
            }
        }

        if (cols > 2) {
            const int *row_up_ptr = matrix + base_up;
            const int *row_mid_ptr = matrix + base_mid;
            const int *row_dn_ptr = matrix + base_dn;
            int *out_mid_ptr = out + base_mid;
            int c = 1;
            while (c <= cols - 2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t up_l = __riscv_vle32_v_i32m1(row_up_ptr + c - 1, vl);
                vint32m1_t up_c = __riscv_vle32_v_i32m1(row_up_ptr + c, vl);
                vint32m1_t up_r = __riscv_vle32_v_i32m1(row_up_ptr + c + 1, vl);

                vint32m1_t md_l = __riscv_vle32_v_i32m1(row_mid_ptr + c - 1, vl);
                vint32m1_t md_c = __riscv_vle32_v_i32m1(row_mid_ptr + c, vl);
                vint32m1_t md_r = __riscv_vle32_v_i32m1(row_mid_ptr + c + 1, vl);

                vint32m1_t dn_l = __riscv_vle32_v_i32m1(row_dn_ptr + c - 1, vl);
                vint32m1_t dn_c = __riscv_vle32_v_i32m1(row_dn_ptr + c, vl);
                vint32m1_t dn_r = __riscv_vle32_v_i32m1(row_dn_ptr + c + 1, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(up_l, up_c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, up_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, md_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, md_c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, md_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, dn_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, dn_c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, dn_r, vl);

                __riscv_vse32_v_i32m1(out_mid_ptr + c, sum, vl);

                const int *mid_ptr = row_mid_ptr + c;
                int *out_ptr = out_mid_ptr + c;
                for (size_t i = 0; i < vl; ++i) {
                    int idx = base_mid + c + (int)i;
                    long long x = mid_ptr[i];
                    if (x < 0) x = -x;

                    int is_prime = 1;
                    if (x <= 1) {
                        is_prime = 0;
                    } else if (x > 3) {
                        if (x % 2 == 0 || x % 3 == 0) {
                            is_prime = 0;
                        } else {
                            for (long long d = 5; d * d <= x; d += 6) {
                                if (x % d == 0 || x % (d + 2) == 0) {
                                    is_prime = 0;
                                    break;
                                }
                            }
                        }
                    }

                    if (!is_prime) {
                        out_ptr[i] = 0;
                    } else {
                        prime_cells++;
                    }
                }

                c += (int)vl;
            }
        }

        {
            int c = cols - 1;
            int idx = base_mid + c;
            long long x = matrix[idx];
            if (x < 0) x = -x;

            int is_prime = 1;
            if (x <= 1) {
                is_prime = 0;
            } else if (x > 3) {
                if (x % 2 == 0 || x % 3 == 0) {
                    is_prime = 0;
                } else {
                    for (long long i = 5; i * i <= x; i += 6) {
                        if (x % i == 0 || x % (i + 2) == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }
            }

            if (!is_prime) {
                out[idx] = 0;
            } else {
                int sum = 0;
                sum += matrix[base_up + (cols - 2)] + matrix[base_up + (cols - 1)];
                sum += matrix[base_mid + (cols - 2)] + matrix[base_mid + (cols - 1)];
                sum += matrix[base_dn + (cols - 2)] + matrix[base_dn + (cols - 1)];
                out[idx] = sum;
                prime_cells++;
            }
        }
    }

    return prime_cells;
}
