/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3037
 * Dataset record id: teacher::codenet_70fc6a6210a90a0d_variant_b::grounded_direct_v1
 * sample_id: codenet_70fc6a6210a90a0d_variant_b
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
void block_neighbor_scale_by_gcd(const int *src, int *dst, int rows, int cols, int block_h, int block_w) {
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int g = 0;
            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int v = src[r * cols + c];
                    if (v < 0) v = -v;

                    if (v != 0) {
                        if (g == 0) {
                            g = v;
                        } else {
                            int x = g;
                            int y = v;
                            int rem = x % y;
                            while (rem != 0) {
                                x = y;
                                y = rem;
                                rem = x % y;
                            }
                            g = y;
                        }
                    }
                    c++;
                }
                r++;
            }

            if (g == 0) g = 1;

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * cols + c;
                    int center = src[idx];
                    int left = (c > 0) ? src[idx - 1] : center;
                    int right = (c + 1 < cols) ? src[idx + 1] : center;
                    int up = (r > 0) ? src[idx - cols] : center;
                    int down = (r + 1 < rows) ? src[idx + cols] : center;

                    int neighborhood_sum = left + right + up + down + 2 * center;
                    dst[idx] = neighborhood_sum / g;
                    c++;
                }
                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighbor_scale_by_gcd(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        while (bc < cols) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int g = 0;
            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int v = src[r * cols + c];
                    if (v < 0) v = -v;

                    if (v != 0) {
                        if (g == 0) {
                            g = v;
                        } else {
                            int x = g;
                            int y = v;
                            int rem = x % y;
                            while (rem != 0) {
                                x = y;
                                y = rem;
                                rem = x % y;
                            }
                            g = y;
                        }
                    }
                    c++;
                }
                r++;
            }

            if (g == 0) g = 1;

            r = br;
            while (r < r_end) {
                int row_base = r * cols;
                int c = bc;

                int interior_start = bc;
                if (interior_start < 1) interior_start = 1;

                int interior_end = c_end;
                if (interior_end > cols - 1) interior_end = cols - 1;

                while (c < interior_start) {
                    int idx = row_base + c;
                    int center = src[idx];
                    int left = (c > 0) ? src[idx - 1] : center;
                    int right = (c + 1 < cols) ? src[idx + 1] : center;
                    int up = (r > 0) ? src[idx - cols] : center;
                    int down = (r + 1 < rows) ? src[idx + cols] : center;
                    int neighborhood_sum = left + right + up + down + 2 * center;
                    dst[idx] = neighborhood_sum / g;
                    c++;
                }

                if (r > 0 && r + 1 < rows) {
                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        const int32_t *p_center = (const int32_t *)&src[row_base + c];
                        const int32_t *p_left = (const int32_t *)&src[row_base + c - 1];
                        const int32_t *p_right = (const int32_t *)&src[row_base + c + 1];
                        const int32_t *p_up = (const int32_t *)&src[(r - 1) * cols + c];
                        const int32_t *p_down = (const int32_t *)&src[(r + 1) * cols + c];

                        vint32m1_t v_center = __riscv_vle32_v_i32m1(p_center, vl);
                        vint32m1_t v_left = __riscv_vle32_v_i32m1(p_left, vl);
                        vint32m1_t v_right = __riscv_vle32_v_i32m1(p_right, vl);
                        vint32m1_t v_up = __riscv_vle32_v_i32m1(p_up, vl);
                        vint32m1_t v_down = __riscv_vle32_v_i32m1(p_down, vl);

                        vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_left, v_right, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                        vint32m1_t v_twoc = __riscv_vmul_vx_i32m1(v_center, 2, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_twoc, vl);

                        vint32m1_t v_out = __riscv_vdiv_vx_i32m1(v_sum, g, vl);
                        __riscv_vse32_v_i32m1((int32_t *)&dst[row_base + c], v_out, vl);

                        c += (int)vl;
                    }
                }

                while (c < c_end) {
                    int idx = row_base + c;
                    int center = src[idx];
                    int left = (c > 0) ? src[idx - 1] : center;
                    int right = (c + 1 < cols) ? src[idx + 1] : center;
                    int up = (r > 0) ? src[idx - cols] : center;
                    int down = (r + 1 < rows) ? src[idx + cols] : center;
                    int neighborhood_sum = left + right + up + down + 2 * center;
                    dst[idx] = neighborhood_sum / g;
                    c++;
                }

                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }
}
