/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5334
 * Dataset record id: teacher::codenet_d40ccc7cf32ec13e_variant_b::grounded_direct_v1
 * sample_id: codenet_d40ccc7cf32ec13e_variant_b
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
int build_padded_block_sums(int rows, int cols, int block_h, int block_w,
                            const int src[rows][cols],
                            int cap_r, int cap_c,
                            int padded[cap_r][cap_c],
                            int block_sum[cap_r][cap_c]) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || cap_r <= 0 || cap_c <= 0) {
        return -1;
    }

    int padded_rows = 1;
    int padded_cols = 1;
    while (padded_rows < rows) {
        padded_rows *= 2;
    }
    while (padded_cols < cols) {
        padded_cols *= 2;
    }

    if (padded_rows > cap_r || padded_cols > cap_c) {
        return -2;
    }

    int r = 0;
    while (r < padded_rows) {
        int c = 0;
        while (c < padded_cols) {
            padded[r][c] = 0;
            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            padded[r][c] = src[r][c];
            c++;
        }
        r++;
    }

    int block_rows = (padded_rows + block_h - 1) / block_h;
    int block_cols = (padded_cols + block_w - 1) / block_w;
    if (block_rows > cap_r || block_cols > cap_c) {
        return -3;
    }

    r = 0;
    while (r < block_rows) {
        int c = 0;
        while (c < block_cols) {
            block_sum[r][c] = 0;
            c++;
        }
        r++;
    }

    int br = 0;
    while (br < padded_rows) {
        int bc = 0;
        while (bc < padded_cols) {
            int sum = 0;
            int rr = br;
            int r_end = br + block_h;
            if (r_end > padded_rows) {
                r_end = padded_rows;
            }

            while (rr < r_end) {
                const int *row_ptr = padded[rr] + bc;
                int cc = bc;
                int c_end = bc + block_w;
                if (c_end > padded_cols) {
                    c_end = padded_cols;
                }

                while (cc < c_end) {
                    sum += *(row_ptr + (cc - bc));
                    cc++;
                }
                rr++;
            }

            block_sum[br / block_h][bc / block_w] = sum;
            bc += block_w;
        }
        br += block_h;
    }

    return block_rows * block_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_padded_block_sums(int rows, int cols, int block_h, int block_w, const int src[rows][cols], int cap_r, int cap_c, int padded[cap_r][cap_c], int block_sum[cap_r][cap_c])
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || cap_r <= 0 || cap_c <= 0) {
        return -1;
    }

    int padded_rows = 1;
    int padded_cols = 1;
    while (padded_rows < rows) {
        padded_rows *= 2;
    }
    while (padded_cols < cols) {
        padded_cols *= 2;
    }

    if (padded_rows > cap_r || padded_cols > cap_c) {
        return -2;
    }

    int r = 0;
    while (r < padded_rows) {
        int c = 0;
        while (c < padded_cols) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(padded_cols - c));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)&padded[r][c], vz, vl);
            c += (int)vl;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - c));
            vint32m8_t vsrc = __riscv_vle32_v_i32m8((const int32_t *)&src[r][c], vl);
            __riscv_vse32_v_i32m8((int32_t *)&padded[r][c], vsrc, vl);
            c += (int)vl;
        }
        r++;
    }

    int block_rows = (padded_rows + block_h - 1) / block_h;
    int block_cols = (padded_cols + block_w - 1) / block_w;
    if (block_rows > cap_r || block_cols > cap_c) {
        return -3;
    }

    r = 0;
    while (r < block_rows) {
        int c = 0;
        while (c < block_cols) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(block_cols - c));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)&block_sum[r][c], vz, vl);
            c += (int)vl;
        }
        r++;
    }

    int br = 0;
    while (br < padded_rows) {
        int bc = 0;
        while (bc < padded_cols) {
            int r_end = br + block_h;
            if (r_end > padded_rows) {
                r_end = padded_rows;
            }
            int c_end = bc + block_w;
            if (c_end > padded_cols) {
                c_end = padded_cols;
            }
            int width = c_end - bc;

            size_t vlmax = __riscv_vsetvl_e32m8((size_t)width);
            vint32m8_t vacc = __riscv_vmv_v_x_i32m8(0, vlmax);

            int rr = br;
            while (rr < r_end) {
                const int *row_ptr = padded[rr] + bc;
                int off = 0;
                while (off < width) {
                    size_t vl = __riscv_vsetvl_e32m8((size_t)(width - off));
                    vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(row_ptr + off), vl);
                    vacc = __riscv_vadd_vv_i32m8(vacc, v, vl);
                    off += (int)vl;
                }
                rr++;
            }

            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vred = __riscv_vredsum_vs_i32m8_i32m1(vacc, v0, vlmax);
            block_sum[br / block_h][bc / block_w] = __riscv_vmv_x_s_i32m1_i32(vred);
            bc += block_w;
        }
        br += block_h;
    }

    return block_rows * block_cols;
}
