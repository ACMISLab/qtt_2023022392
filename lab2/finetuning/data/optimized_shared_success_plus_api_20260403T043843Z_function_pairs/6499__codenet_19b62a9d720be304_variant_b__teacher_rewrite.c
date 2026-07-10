/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6499
 * Dataset record id: teacher::codenet_19b62a9d720be304_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_19b62a9d720be304_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int normalize_gcd_stencil(int rows, int cols, int matrix[rows][cols], int out[rows][cols], int row_gcd[rows])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    int checksum = 0;

    while (r < rows) {
        int c = 0;
        int g = 0;

        while (c < cols) {
            int v = matrix[r][c];
            if (v < 0) {
                v = -v;
            }

            if (v != 0) {
                if (g == 0) {
                    g = v;
                } else {
                    int a = g;
                    int b = v;
                    while (b != 0) {
                        int rem = a % b;
                        a = b;
                        b = rem;
                    }
                    g = a;
                }
            }

            c++;
        }

        if (g == 0) {
            g = 1;
        }
        row_gcd[r] = g;

        c = 0;
        while (c < cols) {
            matrix[r][c] /= g;
            c++;
        }

        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = matrix[r][c];

            if (r > 0) {
                sum += matrix[r - 1][c];
            }
            if (r + 1 < rows) {
                sum += matrix[r + 1][c];
            }
            if (c > 0) {
                sum += matrix[r][c - 1];
            }
            if (c + 1 < cols) {
                sum += matrix[r][c + 1];
            }

            sum += row_gcd[r];
            out[r][c] = sum;
            checksum ^= (sum + r * 17 + c * 31);

            c++;
        }
        r++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_gcd_stencil(int rows, int cols, int matrix[rows][cols], int out[rows][cols], int row_gcd[rows])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int g = 0;
        for (int c = 0; c < cols; ++c) {
            int v = matrix[r][c];
            if (v < 0) {
                v = -v;
            }
            if (v != 0) {
                if (g == 0) {
                    g = v;
                } else {
                    int a = g;
                    int b = v;
                    while (b != 0) {
                        int rem = a % b;
                        a = b;
                        b = rem;
                    }
                    g = a;
                    if (g == 1) {
                        break;
                    }
                }
            }
        }

        if (g == 0) {
            g = 1;
        }
        row_gcd[r] = g;

        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][c], vl);
            vrow = __riscv_vdiv_vx_i32m1(vrow, g, vl);
            __riscv_vse32_v_i32m1((int32_t *)&matrix[r][c], vrow, vl);
            c += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vuint32m1_t vchk = __riscv_vmv_v_x_u32m1(0u, vlmax);
    int checksum_scalar = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix[r];
        const int *row_up = (r > 0) ? matrix[r - 1] : 0;
        const int *row_dn = (r + 1 < rows) ? matrix[r + 1] : 0;
        int *row_out = out[r];
        int rg = row_gcd[r];

        if (cols == 1) {
            int sum0 = row[0];
            if (row_up) {
                sum0 += row_up[0];
            }
            if (row_dn) {
                sum0 += row_dn[0];
            }
            sum0 += rg;
            row_out[0] = sum0;
            checksum_scalar ^= (sum0 + r * 17);
            continue;
        }

        int sum_first = row[0] + row[1] + rg;
        if (row_up) {
            sum_first += row_up[0];
        }
        if (row_dn) {
            sum_first += row_dn[0];
        }
        row_out[0] = sum_first;
        checksum_scalar ^= (sum_first + r * 17);

        if (cols > 2) {
            for (int c = 1; c < cols - 1;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                if (row_up) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                }
                if (row_dn) {
                    vint32m1_t vdn = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdn, vl);
                }

                vsum = __riscv_vadd_vx_i32m1(vsum, rg, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row_out + c), vsum, vl);

                vuint32m1_t vsum_u = __riscv_vreinterpret_v_i32m1_u32m1(vsum);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);
                vuint32m1_t vcol_term = __riscv_vmul_vx_u32m1(vcol, 31u, vl);
                vuint32m1_t vval = __riscv_vadd_vx_u32m1(vsum_u, (uint32_t)(r * 17), vl);
                vval = __riscv_vadd_vv_u32m1(vval, vcol_term, vl);
                vchk = __riscv_vxor_vv_u32m1(vchk, vval, vl);

                c += (int)vl;
            }
        }

        int last = cols - 1;
        int sum_last = row[last] + row[last - 1] + rg;
        if (row_up) {
            sum_last += row_up[last];
        }
        if (row_dn) {
            sum_last += row_dn[last];
        }
        row_out[last] = sum_last;
        checksum_scalar ^= (sum_last + r * 17 + last * 31);
    }

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vred = __riscv_vredxor_vs_u32m1_u32m1(vchk, __riscv_vmv_v_x_u32m1(0u, vlmax), vlmax);
    uint32_t chk = __riscv_vmv_x_s_u32m1_u32(vred);
    chk ^= (uint32_t)checksum_scalar;
    return (int)chk;
}
