/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2680
 * Dataset record id: teacher::codenet_6293d3e07800961e_variant_b::grounded_direct_v1
 * sample_id: codenet_6293d3e07800961e_variant_b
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
int build_block_gcd_grid(const int *matrix, int rows, int cols, int stride,
                         int block_h, int block_w,
                         int *gcd_grid, int grid_stride)
{
    if (matrix == 0 || gcd_grid == 0 || rows <= 0 || cols <= 0 ||
        stride < cols || block_h <= 0 || block_w <= 0 || grid_stride <= 0) {
        return 0;
    }

    int blocks_per_row = (cols + block_w - 1) / block_w;
    if (grid_stride < blocks_per_row) {
        return 0;
    }

    int br = 0;
    int out_r = 0;
    int written = 0;

    while (br < rows) {
        int bc = 0;
        int out_c = 0;
        int end_r = br + block_h;
        if (end_r > rows) {
            end_r = rows;
        }

        while (bc < cols) {
            int end_c = bc + block_w;
            if (end_c > cols) {
                end_c = cols;
            }

            int g = 0;
            int r = br;
            while (r < end_r) {
                const int *row_ptr = matrix + r * stride;
                int c = bc;
                while (c < end_c) {
                    int v = row_ptr[c];
                    if (v < 0) {
                        v = -v;
                    }

                    if (v != 0) {
                        if (g == 0) {
                            g = v;
                        } else {
                            int i = g;
                            int j = v;
                            if (i < j) {
                                int t = i;
                                i = j;
                                j = t;
                            }
                            while (j != 0) {
                                int n = i % j;
                                i = j;
                                j = n;
                            }
                            g = i;
                        }
                    }
                    c++;
                }
                r++;
            }

            gcd_grid[out_r * grid_stride + out_c] = g;
            written++;
            out_c++;
            bc += block_w;
        }

        out_r++;
        br += block_h;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_gcd_grid(const int *matrix, int rows, int cols, int stride, int block_h, int block_w, int *gcd_grid, int grid_stride)
{
    if (matrix == 0 || gcd_grid == 0 || rows <= 0 || cols <= 0 ||
        stride < cols || block_h <= 0 || block_w <= 0 || grid_stride <= 0) {
        return 0;
    }

    int blocks_per_row = (cols + block_w - 1) / block_w;
    if (grid_stride < blocks_per_row) {
        return 0;
    }

    int br = 0;
    int out_r = 0;
    int written = 0;

    while (br < rows) {
        int bc = 0;
        int out_c = 0;
        int end_r = br + block_h;
        if (end_r > rows) {
            end_r = rows;
        }

        while (bc < cols) {
            int end_c = bc + block_w;
            if (end_c > cols) {
                end_c = cols;
            }

            int width = end_c - bc;
            size_t vl_init = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vg = __riscv_vmv_v_x_i32m1(0, vl_init);

            for (int r = br; r < end_r; ++r) {
                const int32_t *row_ptr = (const int32_t *)(matrix + r * stride + bc);
                int c = 0;
                while (c < width) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);

                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
                    vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
                    v = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vl);

                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
                    v = __riscv_vmerge_vxm_i32m1(v, 0, mnz, vl);

                    vint32m1_t a = vg;
                    vint32m1_t b = v;
                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                    for (int iter = 0; iter < 64; ++iter) {
                        vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                        vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(b, 0, vl);
                        vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(b, vone, mz, vl);
                        vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b_safe, vl);
                        a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                        b = __riscv_vmerge_vvm_i32m1(b, rem, mb, vl);
                    }
                    vg = a;

                    c += (int)vl;
                }
            }

            int32_t gbuf[vl_init];
            __riscv_vse32_v_i32m1(gbuf, vg, vl_init);
            int g = 0;
            for (size_t i = 0; i < vl_init; ++i) {
                int v = (int)gbuf[i];
                if (v != 0) {
                    if (g == 0) {
                        g = v;
                    } else {
                        int a = g;
                        int b = v;
                        if (a < b) {
                            int t = a;
                            a = b;
                            b = t;
                        }
                        while (b != 0) {
                            int n = a % b;
                            a = b;
                            b = n;
                        }
                        g = a;
                    }
                }
            }

            gcd_grid[out_r * grid_stride + out_c] = g;
            written++;
            out_c++;
            bc += block_w;
        }

        out_r++;
        br += block_h;
    }

    return written;
}
