/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2465
 * Dataset record id: teacher::codenet_5958261328878c50_variant_b::grounded_direct_v1
 * sample_id: codenet_5958261328878c50_variant_b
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
int fill_block_unique_digit_sum(int rows, int cols, const int src[rows][cols], int block_h, int block_w, int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int vis[10] = {0};
            int sum = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int d = src[r][c] % 10;
                    if (d < 0) {
                        d = -d;
                    }
                    if (!vis[d]) {
                        vis[d] = 1;
                        sum += d;
                    }
                }
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    dst[r][c] = sum;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_block_unique_digit_sum(int rows, int cols, const int src[rows][cols], int block_h, int block_w, int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            unsigned seen = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int d = src[r][c] % 10;
                    if (d < 0) {
                        d = -d;
                    }
                    seen |= 1u << (unsigned)d;
                }
            }

            int sum = 0;
            for (int d = 0; d < 10; ++d) {
                if (seen & (1u << (unsigned)d)) {
                    sum += d;
                }
            }

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(sum, vl);
                    __riscv_vse32_v_i32m1(&dst[r][c], v_sum, vl);
                    c += (int)vl;
                }
            }
        }
    }

    return 0;
}
