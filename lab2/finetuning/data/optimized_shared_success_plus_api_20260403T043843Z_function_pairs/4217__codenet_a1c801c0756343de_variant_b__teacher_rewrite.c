/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4217
 * Dataset record id: teacher::codenet_a1c801c0756343de_variant_b::grounded_direct_v1
 * sample_id: codenet_a1c801c0756343de_variant_b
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
int prime_neighborhood_counts(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int max_value, unsigned char is_prime[])
{
    int i, j, r, c, rr, cc;
    int total = 0;

    if (rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (i = 0; i <= max_value; ++i) {
        is_prime[i] = 1u;
    }
    is_prime[0] = 0u;
    if (max_value >= 1) {
        is_prime[1] = 0u;
    }

    for (i = 2; i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (j = i * i; j <= max_value; j += i) {
                is_prime[j] = 0u;
            }
        }
    }

    for (r = 0; r < rows; r += 8) {
        int r_end = r + 8;
        if (r_end > rows) {
            r_end = rows;
        }

        for (c = 0; c < cols; c += 8) {
            int c_end = c + 8;
            if (c_end > cols) {
                c_end = cols;
            }

            for (i = r; i < r_end; ++i) {
                for (j = c; j < c_end; ++j) {
                    int acc = 0;
                    int r0 = (i > 0) ? (i - 1) : 0;
                    int r1 = (i + 1 < rows) ? (i + 1) : (rows - 1);
                    int c0 = (j > 0) ? (j - 1) : 0;
                    int c1 = (j + 1 < cols) ? (j + 1) : (cols - 1);

                    for (rr = r0; rr <= r1; ++rr) {
                        for (cc = c0; cc <= c1; ++cc) {
                            int v = src[rr][cc];
                            if (v >= 0 && v <= max_value && is_prime[v]) {
                                ++acc;
                            }
                        }
                    }

                    dst[i][j] = acc;
                    total += acc;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_neighborhood_counts(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int max_value, unsigned char is_prime[])
{
    int i, j;
    int total = 0;

    if (rows <= 0 || cols <= 0 || max_value < 0) {
        return 0;
    }

    for (i = 0; i <= max_value; ++i) {
        is_prime[i] = 1u;
    }
    is_prime[0] = 0u;
    if (max_value >= 1) {
        is_prime[1] = 0u;
    }

    for (i = 2; i * i <= max_value; ++i) {
        if (is_prime[i]) {
            for (j = i * i; j <= max_value; j += i) {
                is_prime[j] = 0u;
            }
        }
    }

    int row0[cols];
    int row1[cols];
    int row2[cols];
    int *rowbufs[3];
    rowbufs[0] = row0;
    rowbufs[1] = row1;
    rowbufs[2] = row2;

    if (cols <= 2) {
        for (i = 0; i < rows; ++i) {
            int r0 = (i > 0) ? (i - 1) : 0;
            int r1 = (i + 1 < rows) ? (i + 1) : (rows - 1);
            int nr = r1 - r0 + 1;

            for (int rr = r0; rr <= r1; ++rr) {
                int *b = rowbufs[rr - r0];
                for (int c = 0; c < cols; ++c) {
                    int v = src[rr][c];
                    b[c] = (v >= 0 && v <= max_value && is_prime[v]) ? 1 : 0;
                }
            }

            for (j = 0; j < cols; ++j) {
                int c0 = (j > 0) ? (j - 1) : 0;
                int c1 = (j + 1 < cols) ? (j + 1) : (cols - 1);
                int acc = 0;
                for (int k = 0; k < nr; ++k) {
                    int *b = rowbufs[k];
                    for (int cc = c0; cc <= c1; ++cc) {
                        acc += b[cc];
                    }
                }
                dst[i][j] = acc;
                total += acc;
            }
        }
        return total;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vtotal = vzero;

    for (i = 0; i < rows; ++i) {
        int r0 = (i > 0) ? (i - 1) : 0;
        int r1 = (i + 1 < rows) ? (i + 1) : (rows - 1);
        int nr = r1 - r0 + 1;

        for (int rr = r0; rr <= r1; ++rr) {
            int *b = rowbufs[rr - r0];
            for (int c = 0; c < cols; ++c) {
                int v = src[rr][c];
                b[c] = (v >= 0 && v <= max_value && is_prime[v]) ? 1 : 0;
            }
        }

        {
            int acc = 0;
            for (int k = 0; k < nr; ++k) {
                int *b = rowbufs[k];
                acc += b[0];
                acc += b[1];
            }
            dst[i][0] = acc;
            total += acc;
        }

        j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int k = 0; k < nr; ++k) {
                int *b = rowbufs[k];
                vint32m1_t vleft = __riscv_vle32_v_i32m1(&b[j - 1], vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1(&b[j], vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(&b[j + 1], vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
            }

            __riscv_vse32_v_i32m1(&dst[i][j], vacc, vl);
            vtotal = __riscv_vadd_vv_i32m1(vtotal, vacc, vl);
            j += (int)vl;
        }

        {
            int last = cols - 1;
            int acc = 0;
            for (int k = 0; k < nr; ++k) {
                int *b = rowbufs[k];
                acc += b[last - 1];
                acc += b[last];
            }
            dst[i][last] = acc;
            total += acc;
        }
    }

    const vint32m1_t vtotal_sum = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    total += __riscv_vmv_x_s_i32m1_i32(vtotal_sum);

    return total;
}
