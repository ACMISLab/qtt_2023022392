/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6528
 * Dataset record id: teacher::codenet_1d363522d76961d7_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1d363522d76961d7_variant_b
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
int neighborhood_digit_accumulate(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0 || input == 0 || output == 0) {
        return 0;
    }

    int total = 0;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int cell_sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            int v = input[rr][cc];
                            unsigned int u;
                            if (v < 0) {
                                u = (unsigned int)(-(v + 1)) + 1u;
                            } else {
                                u = (unsigned int)v;
                            }

                            unsigned int place = 1u;
                            while (u / place >= 10u && place <= 100000000u) {
                                place *= 10u;
                            }

                            while (place != 0u) {
                                unsigned int digit = u / place;
                                cell_sum += (int)digit;
                                u -= digit * place;
                                place /= 10u;
                            }
                        }
                        cc++;
                    }
                }
                rr++;
            }

            output[r][c] = cell_sum;
            total += cell_sum;
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_digit_accumulate(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0 || input == 0 || output == 0) {
        return 0;
    }

    int total = 0;
    if (rows < 3 || cols < 4) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int cell_sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int v = input[rr][cc];
                        unsigned int u = (v < 0) ? ((unsigned int)(-(v + 1)) + 1u) : (unsigned int)v;
                        int dsum = 0;
                        do {
                            dsum += (int)(u % 10u);
                            u /= 10u;
                        } while (u != 0u);
                        cell_sum += dsum;
                    }
                }
                output[r][c] = cell_sum;
                total += cell_sum;
            }
        }
        return total;
    }

    /* Scalar borders: top and bottom rows */
    for (int c = 0; c < cols; ++c) {
        int cell_sum = 0;
        for (int rr = -1; rr <= 1; ++rr) {
            int r0 = 0 + rr;
            if (r0 < 0 || r0 >= rows) {
                continue;
            }
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int v = input[r0][cc];
                unsigned int u = (v < 0) ? ((unsigned int)(-(v + 1)) + 1u) : (unsigned int)v;
                int dsum = 0;
                do {
                    dsum += (int)(u % 10u);
                    u /= 10u;
                } while (u != 0u);
                cell_sum += dsum;
            }
        }
        output[0][c] = cell_sum;
        total += cell_sum;
    }

    for (int c = 0; c < cols; ++c) {
        int cell_sum = 0;
        for (int rr = -1; rr <= 1; ++rr) {
            int r0 = (rows - 1) + rr;
            if (r0 < 0 || r0 >= rows) {
                continue;
            }
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int v = input[r0][cc];
                unsigned int u = (v < 0) ? ((unsigned int)(-(v + 1)) + 1u) : (unsigned int)v;
                int dsum = 0;
                do {
                    dsum += (int)(u % 10u);
                    u /= 10u;
                } while (u != 0u);
                cell_sum += dsum;
            }
        }
        output[rows - 1][c] = cell_sum;
        total += cell_sum;
    }

    /* Scalar borders: left/right columns for middle rows */
    for (int r = 1; r < rows - 1; ++r) {
        for (int edge = 0; edge < 2; ++edge) {
            int c = (edge == 0) ? 0 : (cols - 1);
            int cell_sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (rr < 0 || rr >= rows || cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = input[rr][cc];
                    unsigned int u = (v < 0) ? ((unsigned int)(-(v + 1)) + 1u) : (unsigned int)v;
                    int dsum = 0;
                    do {
                        dsum += (int)(u % 10u);
                        u /= 10u;
                    } while (u != 0u);
                    cell_sum += dsum;
                }
            }
            output[r][c] = cell_sum;
            total += cell_sum;
        }
    }

    /* Vectorized interior */
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vuint32m1_t v_total = __riscv_vmv_v_x_u32m1(0, vlmax);
    const vuint32m1_t v_zero = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vuint32m1_t v_cell = __riscv_vmv_v_x_u32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    vuint32m1_t u = __riscv_vle32_v_u32m1((const uint32_t *)&input[rr][c + dc], vl);
                    vuint32m1_t sign = __riscv_vsrl_vx_u32m1(u, 31, vl);
                    vuint32m1_t mask = __riscv_vsub_vv_u32m1(__riscv_vmv_v_x_u32m1(0, vl), sign, vl);
                    vuint32m1_t u_abs = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(u, mask, vl), mask, vl);

                    vuint32m1_t tmp = u_abs;
                    vuint32m1_t dsum = __riscv_vmv_v_x_u32m1(0, vl);
                    for (int iter = 0; iter < 10; ++iter) {
                        vuint32m1_t digit = __riscv_vremu_vx_u32m1(tmp, 10u, vl);
                        dsum = __riscv_vadd_vv_u32m1(dsum, digit, vl);
                        tmp = __riscv_vdivu_vx_u32m1(tmp, 10u, vl);
                    }

                    v_cell = __riscv_vadd_vv_u32m1(v_cell, dsum, vl);
                }
            }

            __riscv_vse32_v_u32m1((uint32_t *)&output[r][c], v_cell, vl);
            v_total = __riscv_vadd_vv_u32m1(v_total, v_cell, vl);
            c += (int)vl;
        }
    }

    vuint32m1_t v_red = __riscv_vredsum_vs_u32m1_u32m1(v_total, v_zero, vlmax);
    uint32_t sum_buf[1];
    __riscv_vse32_v_u32m1(sum_buf, v_red, 1);
    total += (int)sum_buf[0];
    return total;
}
