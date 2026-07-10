/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4520
 * Dataset record id: teacher::codenet_aed14f4a5f444ff9_variant_b::grounded_direct_v1
 * sample_id: codenet_aed14f4a5f444ff9_variant_b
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
void reverse_blocks_with_stencil(const float *src, float *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int r_limit = br + block_h;
        if (r_limit > rows) {
            r_limit = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_limit = bc + block_w;
            if (c_limit > cols) {
                c_limit = cols;
            }

            int r = br;
            while (r < r_limit) {
                int c = bc;
                while (c < c_limit) {
                    int mirrored_c = c_limit - 1 - (c - bc);
                    float acc = src[r * cols + c];
                    int count = 1;

                    if (r > 0) {
                        acc += src[(r - 1) * cols + c];
                        count++;
                    }
                    if (r + 1 < rows) {
                        acc += src[(r + 1) * cols + c];
                        count++;
                    }
                    if (c > 0) {
                        acc += src[r * cols + (c - 1)];
                        count++;
                    }
                    if (c + 1 < cols) {
                        acc += src[r * cols + (c + 1)];
                        count++;
                    }

                    dst[r * cols + mirrored_c] = acc / (float)count;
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
void reverse_blocks_with_stencil(const float *src, float *dst, int rows, int cols, int block_h, int block_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int r_limit = br + block_h;
        if (r_limit > rows) {
            r_limit = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_limit = bc + block_w;
            if (c_limit > cols) {
                c_limit = cols;
            }

            int mirror_base = c_limit + bc - 1;
            int r = br;
            while (r < r_limit) {
                const float *row = src + (size_t)r * (size_t)cols;
                float *out_row = dst + (size_t)r * (size_t)cols;

                int has_up = (r > 0);
                int has_down = (r + 1 < rows);
                const float *up_row = has_up ? (row - (size_t)cols) : 0;
                const float *down_row = has_down ? (row + (size_t)cols) : 0;
                ptrdiff_t byte_stride_out = -(ptrdiff_t)sizeof(float);

                int mid_start = (bc > 0) ? bc : 1;
                int mid_end = (c_limit < cols - 1) ? c_limit : (cols - 1);

                int c = bc;
                while (c < mid_start) {
                    float acc = row[c];
                    int count = 1;

                    if (has_up) {
                        acc += up_row[c];
                        count++;
                    }
                    if (has_down) {
                        acc += down_row[c];
                        count++;
                    }
                    if (c > 0) {
                        acc += row[c - 1];
                        count++;
                    }
                    if (c + 1 < cols) {
                        acc += row[c + 1];
                        count++;
                    }

                    out_row[mirror_base - c] = acc / (float)count;
                    c++;
                }

                if (mid_start < mid_end) {
                    int count_mid = 3 + has_up + has_down;
                    float inv_count_mid = 1.0f / (float)count_mid;
                    c = mid_start;
                    while (c < mid_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end - c));
                        vfloat32m1_t acc = __riscv_vle32_v_f32m1(row + c, vl);

                        if (has_up) {
                            vfloat32m1_t vup = __riscv_vle32_v_f32m1(up_row + c, vl);
                            acc = __riscv_vfadd_vv_f32m1(acc, vup, vl);
                        }
                        if (has_down) {
                            vfloat32m1_t vdown = __riscv_vle32_v_f32m1(down_row + c, vl);
                            acc = __riscv_vfadd_vv_f32m1(acc, vdown, vl);
                        }

                        vfloat32m1_t vleft = __riscv_vle32_v_f32m1(row + (c - 1), vl);
                        vfloat32m1_t vright = __riscv_vle32_v_f32m1(row + (c + 1), vl);
                        acc = __riscv_vfadd_vv_f32m1(acc, vleft, vl);
                        acc = __riscv_vfadd_vv_f32m1(acc, vright, vl);
                        acc = __riscv_vfmul_vf_f32m1(acc, inv_count_mid, vl);

                        __riscv_vsse32_v_f32m1(out_row + (mirror_base - c), byte_stride_out, acc, vl);
                        c += (int)vl;
                    }
                }

                c = mid_end;
                while (c < c_limit) {
                    float acc = row[c];
                    int count = 1;

                    if (has_up) {
                        acc += up_row[c];
                        count++;
                    }
                    if (has_down) {
                        acc += down_row[c];
                        count++;
                    }
                    if (c > 0) {
                        acc += row[c - 1];
                        count++;
                    }
                    if (c + 1 < cols) {
                        acc += row[c + 1];
                        count++;
                    }

                    out_row[mirror_base - c] = acc / (float)count;
                    c++;
                }

                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }
}
