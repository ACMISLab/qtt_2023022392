/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1719
 * Dataset record id: teacher::codenet_3d723918d4f2ca51_variant_b::grounded_direct_v1
 * sample_id: codenet_3d723918d4f2ca51_variant_b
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
void blocked_neighbor_accumulate(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int asw = 1;
    int tile = 1;
    int limit = rows < cols ? rows : cols;

    while (asw <= limit && asw <= 8) {
        if ((rows % asw) == 0) {
            int tmp = rows / asw;
            if ((cols % asw) == 0 && tmp > 0) {
                tile = asw;
            }
        }
        asw++;
    }

    if (tile < 2 && limit >= 2) {
        tile = 2;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            int block_sum = 0;
            int r = br;
            while (r < r_end) {
                const int *row_ptr = src + r * cols;
                int c = bc;
                while (c < c_end) {
                    block_sum += row_ptr[c];
                    c++;
                }
                r++;
            }

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int neigh_sum = 0;
                    int nr = r - 1;
                    while (nr <= r + 1) {
                        if (nr >= 0 && nr < rows) {
                            const int *nrow = src + nr * cols;
                            int nc = c - 1;
                            while (nc <= c + 1) {
                                if (nc >= 0 && nc < cols) {
                                    neigh_sum += nrow[nc];
                                }
                                nc++;
                            }
                        }
                        nr++;
                    }

                    dst[r * cols + c] = block_sum + neigh_sum - src[r * cols + c];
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
void blocked_neighbor_accumulate(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int asw = 1;
    int tile = 1;
    int limit = rows < cols ? rows : cols;

    while (asw <= limit && asw <= 8) {
        if ((rows % asw) == 0) {
            int tmp = rows / asw;
            if ((cols % asw) == 0 && tmp > 0) {
                tile = asw;
            }
        }
        asw++;
    }

    if (tile < 2 && limit >= 2) {
        tile = 2;
    }

    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            size_t vl_block = __riscv_vsetvl_e32m1((size_t)(c_end - bc));
            vint32m1_t v_block_sum = __riscv_vmv_v_x_i32m1(0, vl_block);

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = src + (size_t)r * (size_t)cols + bc;
                vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl_block);
                v_block_sum = __riscv_vadd_vv_i32m1(v_block_sum, v, vl_block);
            }

            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl_block);
            vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(v_block_sum, v_zero, vl_block);
            int block_sum = __riscv_vmv_x_s_i32m1_i32(v_red);

            for (int r = br; r < r_end; ++r) {
                const int *src_row = src + (size_t)r * (size_t)cols;
                int *dst_row = dst + (size_t)r * (size_t)cols;

                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t neigh = __riscv_vmv_v_x_i32m1(0, vl);

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if ((unsigned)nr >= (unsigned)rows) {
                            continue;
                        }

                        const int *nrow = src + (size_t)nr * (size_t)cols;
                        vint32m1_t v_mid = __riscv_vle32_v_i32m1(nrow + c, vl);

                        int left_scalar = (c > 0) ? nrow[c - 1] : 0;
                        int right_scalar = (c + (int)vl < cols) ? nrow[c + (int)vl] : 0;

                        vint32m1_t v_left = __riscv_vslide1up_vx_i32m1(v_mid, left_scalar, vl);
                        vint32m1_t v_right = __riscv_vslide1down_vx_i32m1(v_mid, right_scalar, vl);

                        vint32m1_t s = __riscv_vadd_vv_i32m1(v_left, v_mid, vl);
                        s = __riscv_vadd_vv_i32m1(s, v_right, vl);
                        neigh = __riscv_vadd_vv_i32m1(neigh, s, vl);
                    }

                    vint32m1_t center = __riscv_vle32_v_i32m1(src_row + c, vl);
                    vint32m1_t out = __riscv_vadd_vx_i32m1(neigh, block_sum, vl);
                    out = __riscv_vsub_vv_i32m1(out, center, vl);
                    __riscv_vse32_v_i32m1(dst_row + c, out, vl);

                    c += (int)vl;
                }
            }
        }
    }
}
