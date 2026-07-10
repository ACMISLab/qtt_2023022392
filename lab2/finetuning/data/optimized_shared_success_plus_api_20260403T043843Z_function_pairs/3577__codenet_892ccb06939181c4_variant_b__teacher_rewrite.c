/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3577
 * Dataset record id: teacher::codenet_892ccb06939181c4_variant_b::grounded_direct_v1
 * sample_id: codenet_892ccb06939181c4_variant_b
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
void block_neighborhood_mix(const int *src, int rows, int cols, int block_h, int block_w, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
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

            long block_sum = 0;
            int block_count = 0;
            for (int r = br; r < r_end; ++r) {
                int row_off = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    block_sum += src[row_off + c];
                    ++block_count;
                }
            }

            int block_avg = block_count > 0 ? (int)(block_sum / block_count) : 0;

            for (int r = br; r < r_end; ++r) {
                int row_off = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = row_off + c;
                    int cross = src[idx];

                    if (r > 0) {
                        cross += src[idx - cols];
                    }
                    if (r + 1 < rows) {
                        cross += src[idx + cols];
                    }
                    if (c > 0) {
                        cross += src[idx - 1];
                    }
                    if (c + 1 < cols) {
                        cross += src[idx + 1];
                    }

                    dst[idx] = cross + block_avg;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_mix(const int *src, int rows, int cols, int block_h, int block_w, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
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

            long block_sum = 0;
            int block_count = (r_end - br) * (c_end - bc);
            for (int r = br; r < r_end; ++r) {
                int row_off = r * cols;
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + row_off + c), vl);
                    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, z, vl);
                    int lane0 = 0;
                    __riscv_vse32_v_i32m1((int32_t *)&lane0, red, 1);
                    block_sum += (long)lane0;
                    c += (int)vl;
                }
            }

            int block_avg = block_count > 0 ? (int)(block_sum / block_count) : 0;

            for (int r = br; r < r_end; ++r) {
                int row_off = r * cols;
                int has_up = (r > 0);
                int has_down = (r + 1 < rows);

                int inner_start = bc > 0 ? bc : 1;
                int inner_end = c_end < (cols - 1) ? c_end : (cols - 1);
                if (inner_start > c_end) inner_start = c_end;
                if (inner_end < inner_start) inner_end = inner_start;

                int c = bc;
                for (; c < inner_start; ++c) {
                    int idx = row_off + c;
                    int cross = src[idx];
                    if (has_up) cross += src[idx - cols];
                    if (has_down) cross += src[idx + cols];
                    if (c > 0) cross += src[idx - 1];
                    if (c + 1 < cols) cross += src[idx + 1];
                    dst[idx] = cross + block_avg;
                }

                while (c < inner_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));
                    const int *base = src + row_off + c;

                    vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)base, vl);
                    if (has_up) {
                        vint32m1_t vu = __riscv_vle32_v_i32m1((const int32_t *)(base - cols), vl);
                        vc = __riscv_vadd_vv_i32m1(vc, vu, vl);
                    }
                    if (has_down) {
                        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(base + cols), vl);
                        vc = __riscv_vadd_vv_i32m1(vc, vd, vl);
                    }
                    vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(base - 1), vl);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(base + 1), vl);
                    vc = __riscv_vadd_vv_i32m1(vc, vlft, vl);
                    vc = __riscv_vadd_vv_i32m1(vc, vrgt, vl);
                    vc = __riscv_vadd_vx_i32m1(vc, block_avg, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(dst + row_off + c), vc, vl);
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int idx = row_off + c;
                    int cross = src[idx];
                    if (has_up) cross += src[idx - cols];
                    if (has_down) cross += src[idx + cols];
                    if (c > 0) cross += src[idx - 1];
                    if (c + 1 < cols) cross += src[idx + 1];
                    dst[idx] = cross + block_avg;
                }
            }
        }
    }
}
