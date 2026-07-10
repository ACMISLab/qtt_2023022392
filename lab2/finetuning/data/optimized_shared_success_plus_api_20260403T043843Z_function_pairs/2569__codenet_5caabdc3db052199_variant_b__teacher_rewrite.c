/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2569
 * Dataset record id: teacher::codenet_5caabdc3db052199_variant_b::grounded_direct_v1
 * sample_id: codenet_5caabdc3db052199_variant_b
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
int normalize_matrix_by_local_gcd(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    int checksum = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int center = src[r][c];
            int g = center < 0 ? -center : center;

            int rr = (r > 0) ? (r - 1) : r;
            int rr_max = (r + 1 < rows) ? (r + 1) : r;

            while (rr <= rr_max) {
                int cc = (c > 0) ? (c - 1) : c;
                int cc_max = (c + 1 < cols) ? (c + 1) : c;

                while (cc <= cc_max) {
                    if (rr != r || cc != c) {
                        int v = src[rr][cc];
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
                                    int t = a % b;
                                    a = b;
                                    b = t;
                                }
                                g = a;
                            }
                        }
                    }
                    cc++;
                }
                rr++;
            }

            dst[r][c] = (g == 0) ? 0 : (center / g);
            checksum += dst[r][c];
            c++;
        }
        r++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_matrix_by_local_gcd(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int center = src[r][c];
            int g = (center < 0) ? -center : center;

            const int rr0 = (r > 0) ? (r - 1) : r;
            const int rr1 = (r + 1 < rows) ? (r + 1) : r;

            for (int rr = rr0; rr <= rr1; ++rr) {
                const int cc0 = (c > 0) ? (c - 1) : c;
                const int cc1 = (c + 1 < cols) ? (c + 1) : c;
                for (int cc = cc0; cc <= cc1; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }

                    int v = src[rr][cc];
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
                                int t = a % b;
                                a = b;
                                b = t;
                            }
                            g = a;
                        }
                    }
                }
            }

            dst[r][c] = (g == 0) ? 0 : (center / g);
        }

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vout = __riscv_vle32_v_i32m1((const int32_t *)&dst[r][c], vl);
            vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vout, vl);
            c += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
