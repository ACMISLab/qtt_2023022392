/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6582
 * Dataset record id: teacher::codenet_177fd2f6538e612c_variant_b::typed_lane_retry_v1
 * sample_id: codenet_177fd2f6538e612c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void tiled_swap_and_neighborhood_sum(int rows, int cols, int tile, int a[rows][cols], int b[rows][cols], int out[rows][cols]) {
    if (rows <= 0 || cols <= 0 || tile <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int tmp = a[r][c];
                    a[r][c] = b[r][c];
                    b[r][c] = tmp;

                    int sum = a[r][c];
                    if (r > 0) {
                        sum += a[r - 1][c];
                    }
                    if (r + 1 < rows) {
                        sum += a[r + 1][c];
                    }
                    if (c > 0) {
                        sum += a[r][c - 1];
                    }
                    if (c + 1 < cols) {
                        sum += a[r][c + 1];
                    }
                    out[r][c] = sum;
                    c++;
                }
                r++;
            }

            bc += tile;
        }

        br += tile;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_swap_and_neighborhood_sum(int rows, int cols, int tile, int a[rows][cols], int b[rows][cols], int out[rows][cols])
{
    if (rows <= 0 || cols <= 0 || tile <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    if (c == 0) {
                        int tmp = a[r][0];
                        a[r][0] = b[r][0];
                        b[r][0] = tmp;

                        int sum = a[r][0];
                        if (r > 0) {
                            sum += a[r - 1][0];
                        }
                        if (r + 1 < rows) {
                            sum += a[r + 1][0];
                        }
                        if (cols > 1) {
                            sum += a[r][1];
                        }
                        out[r][0] = sum;
                        c = 1;
                        continue;
                    }

                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    int32_t *ap = &a[r][c];
                    int32_t *bp = &b[r][c];
                    int32_t *op = &out[r][c];

                    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)ap, vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)bp, vl);

                    __riscv_vse32_v_i32m1((int32_t *)ap, vb, vl);
                    __riscv_vse32_v_i32m1((int32_t *)bp, va, vl);

                    vint32m1_t vsum = vb;
                    if (r > 0) {
                        vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)&a[r - 1][c], vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    }
                    if (r + 1 < rows) {
                        vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)&a[r + 1][c], vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                    }

                    int32_t left_scalar = a[r][c - 1];
                    vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(vb, left_scalar, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);

                    int32_t right_scalar = ((c + (int)vl) < cols) ? a[r][c + (int)vl] : 0;
                    vint32m1_t vright = __riscv_vslide1down_vx_i32m1(va, right_scalar, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                    __riscv_vse32_v_i32m1((int32_t *)op, vsum, vl);
                    c += (int)vl;
                }
                r++;
            }

            bc += tile;
        }

        br += tile;
    }
}
