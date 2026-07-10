/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4106
 * Dataset record id: teacher::codenet_9da402459a130f91_variant_b::grounded_direct_v1
 * sample_id: codenet_9da402459a130f91_variant_b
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
void blocked_side_max_smooth(const int *src, int rows, int cols, int src_ld, int *dst, int dst_ld) {
    int r, c, br, bc;

    for (r = 0; r < rows; ++r) {
        const int *srow = src + r * src_ld;
        int *drow = dst + r * dst_ld;
        for (c = 0; c < cols; ++c) {
            drow[c] = srow[c];
        }
    }

    for (br = 1; br < rows - 1; br += 2) {
        int r_end = br + 2;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (bc = 1; bc < cols - 1; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int left_max = src[(r - 1) * src_ld + (c - 1)];
                    int right_max = src[(r - 1) * src_ld + (c + 1)];
                    int sum = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        const int *prow = src + (r + dr) * src_ld;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int v = prow[c + dc];
                            sum += v;
                            if (dc <= 0 && v > left_max) {
                                left_max = v;
                            }
                            if (dc >= 0 && v > right_max) {
                                right_max = v;
                            }
                        }
                    }

                    int z = left_max > right_max ? left_max : right_max;
                    dst[r * dst_ld + c] = (2 * src[r * src_ld + c] + z + sum / 9) / 4;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_side_max_smooth(const int *src, int rows, int cols, int src_ld, int *dst, int dst_ld)
{
    int r, c;

    for (r = 0; r < rows; ++r) {
        const int *srow = src + r * src_ld;
        int *drow = dst + r * dst_ld;
        int x = 0;
        while (x < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - x));
            vint32m1_t v = __riscv_vle32_v_i32m1(srow + x, vl);
            __riscv_vse32_v_i32m1(drow + x, v, vl);
            x += (int)vl;
        }
    }

    if (rows <= 2 || cols <= 2) {
        return;
    }

    if (src == dst && src_ld == dst_ld) {
        for (r = 1; r < rows - 1; ++r) {
            for (c = 1; c < cols - 1; ++c) {
                int left_max = src[(r - 1) * src_ld + (c - 1)];
                int right_max = src[(r - 1) * src_ld + (c + 1)];
                int sum = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    const int *prow = src + (r + dr) * src_ld;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int v = prow[c + dc];
                        sum += v;
                        if (dc <= 0 && v > left_max) {
                            left_max = v;
                        }
                        if (dc >= 0 && v > right_max) {
                            right_max = v;
                        }
                    }
                }

                int z = left_max > right_max ? left_max : right_max;
                dst[r * dst_ld + c] = (2 * src[r * src_ld + c] + z + sum / 9) / 4;
            }
        }
        return;
    }

    for (r = 1; r < rows - 1; ++r) {
        const int *row_m1 = src + (r - 1) * src_ld;
        const int *row_0 = src + r * src_ld;
        const int *row_p1 = src + (r + 1) * src_ld;
        int *drow = dst + r * dst_ld;

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t a00 = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
            vint32m1_t a01 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t a02 = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);
            vint32m1_t a10 = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
            vint32m1_t a11 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t a12 = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);
            vint32m1_t a20 = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
            vint32m1_t a21 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t a22 = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(a00, a01, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a02, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a10, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a11, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a12, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a20, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a21, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a22, vl);

            vint32m1_t vmax0 = __riscv_vmax_vv_i32m1(a00, a01, vl);
            vmax0 = __riscv_vmax_vv_i32m1(vmax0, a02, vl);
            vmax0 = __riscv_vmax_vv_i32m1(vmax0, a10, vl);
            vmax0 = __riscv_vmax_vv_i32m1(vmax0, a11, vl);
            vmax0 = __riscv_vmax_vv_i32m1(vmax0, a12, vl);
            vmax0 = __riscv_vmax_vv_i32m1(vmax0, a20, vl);
            vmax0 = __riscv_vmax_vv_i32m1(vmax0, a21, vl);
            vmax0 = __riscv_vmax_vv_i32m1(vmax0, a22, vl);

            vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 9, vl);
            vint32m1_t two_center = __riscv_vmul_vx_i32m1(a11, 2, vl);
            vint32m1_t numer = __riscv_vadd_vv_i32m1(two_center, vmax0, vl);
            numer = __riscv_vadd_vv_i32m1(numer, avg, vl);
            vint32m1_t outv = __riscv_vdiv_vx_i32m1(numer, 4, vl);

            __riscv_vse32_v_i32m1(drow + c, outv, vl);
            c += (int)vl;
        }
    }
}
