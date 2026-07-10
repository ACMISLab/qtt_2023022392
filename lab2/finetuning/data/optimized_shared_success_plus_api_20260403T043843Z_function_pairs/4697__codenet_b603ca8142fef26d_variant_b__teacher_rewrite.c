/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4697
 * Dataset record id: teacher::codenet_b603ca8142fef26d_variant_b::grounded_direct_v1
 * sample_id: codenet_b603ca8142fef26d_variant_b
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
void edge_aware_tile_accumulate(const float *src, float *dst, int rows, int cols, int stride, int tile_h, int tile_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    int block_r = 0;
    while (block_r < rows) {
        int r_stop = block_r + tile_h;
        if (r_stop > rows) {
            r_stop = rows;
        }

        int block_c = 0;
        while (block_c < cols) {
            int c_stop = block_c + tile_w;
            if (c_stop > cols) {
                c_stop = cols;
            }

            int r = block_r;
            while (r < r_stop) {
                int c = block_c;
                while (c < c_stop) {
                    float acc = 0.0f;
                    int count = 0;

                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    acc += src[rr * stride + cc];
                                    count += 1;
                                }
                                cc += 1;
                            }
                        }
                        rr += 1;
                    }

                    dst[r * stride + c] = acc / (float)count;
                    c += 1;
                }
                r += 1;
            }

            block_c = c_stop;
        }

        block_r = r_stop;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void edge_aware_tile_accumulate(const float *src, float *dst, int rows, int cols, int stride, int tile_h, int tile_w)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    const float inv9 = 1.0f / 9.0f;
    int block_r = 0;
    while (block_r < rows) {
        int r_stop = block_r + tile_h;
        if (r_stop > rows) {
            r_stop = rows;
        }

        int block_c = 0;
        while (block_c < cols) {
            int c_stop = block_c + tile_w;
            if (c_stop > cols) {
                c_stop = cols;
            }

            int r = block_r;
            while (r < r_stop) {
                int c = block_c;
                int rr_start = r - 1;
                if (rr_start < 0) {
                    rr_start = 0;
                }
                int rr_end = r + 1;
                if (rr_end >= rows) {
                    rr_end = rows - 1;
                }

                if (r > 0 && r + 1 < rows && cols >= 3) {
                    int vec_start = c;
                    if (vec_start < 1) {
                        vec_start = 1;
                    }
                    int vec_end = c_stop;
                    if (vec_end > cols - 1) {
                        vec_end = cols - 1;
                    }

                    while (c < vec_start) {
                        float acc = 0.0f;
                        int cc_start = c - 1;
                        if (cc_start < 0) {
                            cc_start = 0;
                        }
                        int cc_end = c + 1;
                        if (cc_end >= cols) {
                            cc_end = cols - 1;
                        }
                        int rr = rr_start;
                        while (rr <= rr_end) {
                            const float *rowp = src + rr * stride;
                            int cc = cc_start;
                            while (cc <= cc_end) {
                                acc += rowp[cc];
                                cc += 1;
                            }
                            rr += 1;
                        }
                        int count = (rr_end - rr_start + 1) * (cc_end - cc_start + 1);
                        dst[r * stride + c] = acc / (float)count;
                        c += 1;
                    }

                    if (vec_start < vec_end) {
                        const float *row_top = src + (r - 1) * stride;
                        const float *row_mid = src + r * stride;
                        const float *row_bot = src + (r + 1) * stride;
                        float *out_row = dst + r * stride;

                        while (c < vec_end) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                            vfloat32m1_t t0 = __riscv_vle32_v_f32m1(row_top + c - 1, vl);
                            vfloat32m1_t t1 = __riscv_vle32_v_f32m1(row_top + c, vl);
                            vfloat32m1_t t2 = __riscv_vle32_v_f32m1(row_top + c + 1, vl);

                            vfloat32m1_t m0 = __riscv_vle32_v_f32m1(row_mid + c - 1, vl);
                            vfloat32m1_t m1 = __riscv_vle32_v_f32m1(row_mid + c, vl);
                            vfloat32m1_t m2 = __riscv_vle32_v_f32m1(row_mid + c + 1, vl);

                            vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_bot + c - 1, vl);
                            vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_bot + c, vl);
                            vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_bot + c + 1, vl);

                            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(t0, t1, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, t2, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, m0, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, m1, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, m2, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);

                            vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
                            __riscv_vse32_v_f32m1(out_row + c, avg, vl);

                            c += (int)vl;
                        }
                    }
                }

                while (c < c_stop) {
                    float acc = 0.0f;
                    int cc_start = c - 1;
                    if (cc_start < 0) {
                        cc_start = 0;
                    }
                    int cc_end = c + 1;
                    if (cc_end >= cols) {
                        cc_end = cols - 1;
                    }
                    int rr = rr_start;
                    while (rr <= rr_end) {
                        const float *rowp = src + rr * stride;
                        int cc = cc_start;
                        while (cc <= cc_end) {
                            acc += rowp[cc];
                            cc += 1;
                        }
                        rr += 1;
                    }
                    int count = (rr_end - rr_start + 1) * (cc_end - cc_start + 1);
                    dst[r * stride + c] = acc / (float)count;
                    c += 1;
                }

                r += 1;
            }

            block_c = c_stop;
        }

        block_r = r_stop;
    }
}
