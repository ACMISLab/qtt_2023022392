/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2436
 * Dataset record id: teacher::codenet_584002554d17c6fd_variant_b::grounded_direct_v1
 * sample_id: codenet_584002554d17c6fd_variant_b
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
int build_prime_neighbor_prefix(const int *matrix, int rows, int cols, int *prefix_out)
{
    int r, c, dr, dc;
    int total_added = 0;

    if (matrix == 0 || prefix_out == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int local_count = 0;

            for (dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                for (dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    int value;
                    int is_prime = 0;
                    int d;

                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    value = matrix[nr * cols + nc];
                    if (value == 2 || value == 3 || value == 5) {
                        is_prime = 1;
                    } else if (value > 5 && value % 2 != 0 && value % 3 != 0 && value % 5 != 0) {
                        is_prime = 1;
                        for (d = 7; d <= value / d; d += 2) {
                            if (value % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    if (is_prime) {
                        local_count += 1;
                    }
                }
            }

            total_added += local_count;
            prefix_out[r * cols + c] = total_added;
        }
    }

    return total_added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_neighbor_prefix(const int *matrix, int rows, int cols, int *prefix_out)
{
    int total_added = 0;

    if (matrix == 0 || prefix_out == 0 || rows <= 0 || cols <= 0) {
        return 0;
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
        const int *row = matrix;
        for (int c = 0; c < cols; ++c) {
            int value = row[c];
            int is_prime = 0;
            if (value == 2 || value == 3 || value == 5) {
                is_prime = 1;
            } else if (value > 5 && (value & 1) && value % 3 != 0 && value % 5 != 0) {
                is_prime = 1;
                for (int d = 7; d <= value / d; d += 2) {
                    if (value % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
            curr[c] = is_prime;
        }
    }

    if (rows > 1) {
        const int *row = matrix + cols;
        for (int c = 0; c < cols; ++c) {
            int value = row[c];
            int is_prime = 0;
            if (value == 2 || value == 3 || value == 5) {
                is_prime = 1;
            } else if (value > 5 && (value & 1) && value % 3 != 0 && value % 5 != 0) {
                is_prime = 1;
                for (int d = 7; d <= value / d; d += 2) {
                    if (value % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
            next[c] = is_prime;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *rowm1 = (r > 0) ? prev : 0;
        int *row0 = curr;
        int *rowp1 = (r + 1 < rows) ? next : 0;

        {
            int lc = 0;
            if (rowm1) {
                lc += rowm1[0];
                if (cols > 1) lc += rowm1[1];
            }
            lc += row0[0];
            if (cols > 1) lc += row0[1];
            if (rowp1) {
                lc += rowp1[0];
                if (cols > 1) lc += rowp1[1];
            }
            total_added += lc;
            prefix_out[r * cols] = total_added;
        }

        if (cols > 2) {
            int base = r * cols;
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

                if (rowm1) {
                    vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + c - 1), vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + c), vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + c + 1), vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a0, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a2, vl);
                }

                {
                    vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c - 1), vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a0, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a2, vl);
                }

                if (rowp1) {
                    vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c - 1), vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c), vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + c + 1), vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a0, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a2, vl);
                }

                vint32m1_t prefix = sumv;
                for (size_t shift = 1; shift < vl; shift <<= 1) {
                    vint32m1_t shifted = __riscv_vmv_v_x_i32m1(0, vl);
                    shifted = __riscv_vslideup_vx_i32m1(shifted, prefix, shift, vl);
                    prefix = __riscv_vadd_vv_i32m1(prefix, shifted, vl);
                }

                vint32m1_t outv = __riscv_vadd_vx_i32m1(prefix, (int32_t)total_added, vl);
                __riscv_vse32_v_i32m1((int32_t *)(prefix_out + base + c), outv, vl);
                total_added = prefix_out[base + c + (int)vl - 1];

                c += (int)vl;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int lc = 0;
            if (rowm1) {
                lc += rowm1[c];
                lc += rowm1[c - 1];
            }
            lc += row0[c];
            lc += row0[c - 1];
            if (rowp1) {
                lc += rowp1[c];
                lc += rowp1[c - 1];
            }
            total_added += lc;
            prefix_out[r * cols + c] = total_added;
        }

        if (r + 1 < rows) {
            int *old_prev = prev;
            prev = curr;
            curr = next;
            next = old_prev;

            if (r + 2 < rows) {
                const int *row = matrix + (r + 2) * cols;
                for (int c = 0; c < cols; ++c) {
                    int value = row[c];
                    int is_prime = 0;
                    if (value == 2 || value == 3 || value == 5) {
                        is_prime = 1;
                    } else if (value > 5 && (value & 1) && value % 3 != 0 && value % 5 != 0) {
                        is_prime = 1;
                        for (int d = 7; d <= value / d; d += 2) {
                            if (value % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }
                    next[c] = is_prime;
                }
            } else {
                for (int c = 0; c < cols; ++c) {
                    next[c] = 0;
                }
            }
        }
    }

    return total_added;
}
