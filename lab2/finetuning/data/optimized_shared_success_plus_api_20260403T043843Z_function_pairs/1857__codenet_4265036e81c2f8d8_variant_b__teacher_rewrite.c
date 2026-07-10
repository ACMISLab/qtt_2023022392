/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1857
 * Dataset record id: teacher::codenet_4265036e81c2f8d8_variant_b::grounded_direct_v1
 * sample_id: codenet_4265036e81c2f8d8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void tiled_cross_blur(const float *src, float *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    const int block = 8;
    float tile[10][10];

    for (int bi = 0; bi < rows; bi += block) {
        int bh = rows - bi;
        if (bh > block) {
            bh = block;
        }

        for (int bj = 0; bj < cols; bj += block) {
            int bw = cols - bj;
            if (bw > block) {
                bw = block;
            }

            for (int i = 0; i < bh + 2; ++i) {
                int gi = bi + i - 1;
                if (gi < 0) {
                    gi = 0;
                } else if (gi >= rows) {
                    gi = rows - 1;
                }

                for (int j = 0; j < bw + 2; ++j) {
                    int gj = bj + j - 1;
                    if (gj < 0) {
                        gj = 0;
                    } else if (gj >= cols) {
                        gj = cols - 1;
                    }
                    tile[i][j] = src[gi * cols + gj];
                }
            }

            for (int i = 1; i <= bh; ++i) {
                int out_base = (bi + i - 1) * cols + bj;
                for (int j = 1; j <= bw; ++j) {
                    float center = tile[i][j];
                    float up = tile[i - 1][j];
                    float down = tile[i + 1][j];
                    float left = tile[i][j - 1];
                    float right = tile[i][j + 1];
                    dst[out_base + (j - 1)] = (center * 4.0f + up + down + left + right) * 0.125f;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_cross_blur(const float *src, float *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    const int block = 8;
    float tile[10][10];

    for (int bi = 0; bi < rows; bi += block) {
        int bh = rows - bi;
        if (bh > block) {
            bh = block;
        }

        for (int bj = 0; bj < cols; bj += block) {
            int bw = cols - bj;
            if (bw > block) {
                bw = block;
            }

            for (int i = 0; i < bh + 2; ++i) {
                int gi = bi + i - 1;
                if (gi < 0) {
                    gi = 0;
                } else if (gi >= rows) {
                    gi = rows - 1;
                }

                for (int j = 0; j < bw + 2; ++j) {
                    int gj = bj + j - 1;
                    if (gj < 0) {
                        gj = 0;
                    } else if (gj >= cols) {
                        gj = cols - 1;
                    }
                    tile[i][j] = src[gi * cols + gj];
                }
            }

            for (int i = 1; i <= bh; ++i) {
                float *outp = dst + (bi + i - 1) * cols + bj;
                float *tile_row = tile[i];
                float *tile_row_up = tile[i - 1];
                float *tile_row_down = tile[i + 1];
                int j = 1;
                while (j <= bw) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(bw - j + 1));

                    vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(&tile_row[j], vl);
                    vfloat32m1_t vup = __riscv_vle32_v_f32m1(&tile_row_up[j], vl);
                    vfloat32m1_t vdown = __riscv_vle32_v_f32m1(&tile_row_down[j], vl);
                    vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&tile_row[j - 1], vl);
                    vfloat32m1_t vright = __riscv_vle32_v_f32m1(&tile_row[j + 1], vl);

                    vfloat32m1_t vacc = __riscv_vfmul_vf_f32m1(vcenter, 4.0f, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, vup, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, vdown, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, vleft, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, vright, vl);
                    vacc = __riscv_vfmul_vf_f32m1(vacc, 0.125f, vl);

                    __riscv_vse32_v_f32m1(&outp[j - 1], vacc, vl);
                    j += (int)vl;
                }
            }
        }
    }
}
