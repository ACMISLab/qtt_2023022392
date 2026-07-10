/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0485
 * Dataset record id: teacher::codenet_0deaa29eb74f1051_variant_b::grounded_direct_v1
 * sample_id: codenet_0deaa29eb74f1051_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void smooth_blocks_5point(const float *src, float *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_h < 1) {
        block_h = 1;
    }
    if (block_w < 1) {
        block_w = 1;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_stop = br + block_h;
        if (r_stop > rows) {
            r_stop = rows;
        }

        while (bc < cols) {
            int c_stop = bc + block_w;
            if (c_stop > cols) {
                c_stop = cols;
            }

            int r = br;
            while (r < r_stop) {
                int c = bc;
                while (c < c_stop) {
                    int idx = r * cols + c;
                    float sum = src[idx];
                    int cnt = 1;

                    if (r > 0) {
                        sum += src[(r - 1) * cols + c];
                        cnt++;
                    }
                    if (r + 1 < rows) {
                        sum += src[(r + 1) * cols + c];
                        cnt++;
                    }
                    if (c > 0) {
                        sum += src[r * cols + (c - 1)];
                        cnt++;
                    }
                    if (c + 1 < cols) {
                        sum += src[r * cols + (c + 1)];
                        cnt++;
                    }

                    dst[idx] = sum / (float)cnt;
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
void smooth_blocks_5point(const float *src, float *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    if (block_h < 1) {
        block_h = 1;
    }
    if (block_w < 1) {
        block_w = 1;
    }

    int br = 0;
    while (br < rows) {
        int r_stop = br + block_h;
        if (r_stop > rows) {
            r_stop = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_stop = bc + block_w;
            if (c_stop > cols) {
                c_stop = cols;
            }

            int r = br;
            while (r < r_stop) {
                int row_base = r * cols;
                int has_up = (r > 0);
                int has_down = (r + 1 < rows);
                const float *src_row = src + row_base;
                const float *src_up = has_up ? (src_row - cols) : src_row;
                const float *src_down = has_down ? (src_row + cols) : src_row;
                float *dst_row = dst + row_base;

                int interior_start = bc;
                if (interior_start < 1) {
                    interior_start = 1;
                }

                int interior_end = c_stop;
                if (interior_end > cols - 1) {
                    interior_end = cols - 1;
                }
                if (interior_end < interior_start) {
                    interior_end = interior_start;
                }

                int c = bc;
                while (c < interior_start) {
                    int idx = row_base + c;
                    float sum = src_row[c];
                    int cnt = 1;

                    if (has_up) {
                        sum += src_up[c];
                        cnt++;
                    }
                    if (has_down) {
                        sum += src_down[c];
                        cnt++;
                    }
                    if (c > 0) {
                        sum += src_row[c - 1];
                        cnt++;
                    }
                    if (c + 1 < cols) {
                        sum += src_row[c + 1];
                        cnt++;
                    }

                    dst_row[c] = sum / (float)cnt;
                    c++;
                }

                c = interior_start;
                if (c < interior_end) {
                    int cnt = 3 + has_up + has_down;
                    float inv_cnt = 1.0f / (float)cnt;

                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        vfloat32m1_t vsum = __riscv_vle32_v_f32m1(src_row + c, vl);

                        if (has_up) {
                            vfloat32m1_t vup = __riscv_vle32_v_f32m1(src_up + c, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, vup, vl);
                        }
                        if (has_down) {
                            vfloat32m1_t vdown = __riscv_vle32_v_f32m1(src_down + c, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, vdown, vl);
                        }

                        vfloat32m1_t vleft = __riscv_vle32_v_f32m1(src_row + c - 1, vl);
                        vfloat32m1_t vright = __riscv_vle32_v_f32m1(src_row + c + 1, vl);

                        vsum = __riscv_vfadd_vv_f32m1(vsum, vleft, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, vright, vl);

                        vfloat32m1_t vavg = __riscv_vfmul_vf_f32m1(vsum, inv_cnt, vl);
                        __riscv_vse32_v_f32m1(dst_row + c, vavg, vl);

                        c += (int)vl;
                    }
                }

                c = interior_end;
                while (c < c_stop) {
                    int idx = row_base + c;
                    float sum = src_row[c];
                    int cnt = 1;

                    if (has_up) {
                        sum += src_up[c];
                        cnt++;
                    }
                    if (has_down) {
                        sum += src_down[c];
                        cnt++;
                    }
                    if (c > 0) {
                        sum += src_row[c - 1];
                        cnt++;
                    }
                    if (c + 1 < cols) {
                        sum += src_row[c + 1];
                        cnt++;
                    }

                    dst_row[c] = sum / (float)cnt;
                    c++;
                }

                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }
}
