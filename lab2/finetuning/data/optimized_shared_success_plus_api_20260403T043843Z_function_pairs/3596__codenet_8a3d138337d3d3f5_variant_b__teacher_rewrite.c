/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3596
 * Dataset record id: teacher::codenet_8a3d138337d3d3f5_variant_b::grounded_direct_v1
 * sample_id: codenet_8a3d138337d3d3f5_variant_b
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
int summarize_block_neighborhoods(const float *src, int rows, int cols, int stride,
                                  int block_h, int block_w, float threshold,
                                  float *block_sum, unsigned char *block_flag) {
    if (!src || !block_sum || !block_flag ||
        rows <= 0 || cols <= 0 || stride < cols ||
        block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int blocks_r = (rows + block_h - 1) / block_h;
    int blocks_c = (cols + block_w - 1) / block_w;
    int active_blocks = 0;
    int out_idx = 0;

    for (int br = 0; br < blocks_r; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bc = 0; bc < blocks_c; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            float acc = 0.0f;
            int samples = 0;

            if ((r1 - r0) >= 2 && (c1 - c0) >= 2) {
                for (int r = r0; r < r1 - 1; ++r) {
                    const float *row0 = src + r * stride;
                    const float *row1 = row0 + stride;
                    for (int c = c0; c < c1 - 1; ++c) {
                        float neighborhood = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
                        acc += neighborhood * 0.25f;
                        ++samples;
                    }
                }
            } else {
                for (int r = r0; r < r1; ++r) {
                    const float *row = src + r * stride;
                    for (int c = c0; c < c1; ++c) {
                        acc += row[c];
                        ++samples;
                    }
                }
            }

            float score = (samples > 0) ? (acc / (float)samples) : 0.0f;
            block_sum[out_idx] = score;
            if (score >= threshold) {
                block_flag[out_idx] = 1u;
                ++active_blocks;
            } else {
                block_flag[out_idx] = 0u;
            }
            ++out_idx;
        }
    }

    return active_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_block_neighborhoods(const float *src, int rows, int cols, int stride, int block_h, int block_w, float threshold, float *block_sum, unsigned char *block_flag)
{
    if (!src || !block_sum || !block_flag || rows <= 0 || cols <= 0 || stride < cols || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int blocks_r = (rows + block_h - 1) / block_h;
    int blocks_c = (cols + block_w - 1) / block_w;
    int active_blocks = 0;
    int out_idx = 0;

    for (int br = 0; br < blocks_r; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bc = 0; bc < blocks_c; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            int h = r1 - r0;
            int w = c1 - c0;
            int samples = 0;
            float acc_tail = 0.0f;
            float acc_vec = 0.0f;

            if (h >= 2 && w >= 2) {
                int rows_n = h - 1;
                int cols_n = w - 1;
                samples = rows_n * cols_n;

                size_t vl = __riscv_vsetvl_e32m1((size_t)cols_n);
                int cols_vec = (int)vl * (cols_n / (int)vl);
                vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

                for (int r = r0; r < r1 - 1; ++r) {
                    const float *row0 = src + r * stride;
                    const float *row1 = row0 + stride;

                    for (int off = 0; off < cols_vec; off += (int)vl) {
                        int c = c0 + off;
                        vfloat32m1_t v00 = __riscv_vle32_v_f32m1(row0 + c, vl);
                        vfloat32m1_t v01 = __riscv_vle32_v_f32m1(row0 + c + 1, vl);
                        vfloat32m1_t v10 = __riscv_vle32_v_f32m1(row1 + c, vl);
                        vfloat32m1_t v11 = __riscv_vle32_v_f32m1(row1 + c + 1, vl);

                        vfloat32m1_t vs = __riscv_vfadd_vv_f32m1(v00, v01, vl);
                        vs = __riscv_vfadd_vv_f32m1(vs, v10, vl);
                        vs = __riscv_vfadd_vv_f32m1(vs, v11, vl);
                        vacc = __riscv_vfadd_vv_f32m1(vacc, vs, vl);
                    }

                    for (int c = c0 + cols_vec; c < c0 + cols_n; ++c) {
                        float s = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
                        acc_tail += s;
                    }
                }

                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl);
                __riscv_vse32_v_f32m1(&acc_vec, vsum, 1);

                float acc = (acc_vec + acc_tail) * 0.25f;
                float score = (samples > 0) ? (acc / (float)samples) : 0.0f;
                block_sum[out_idx] = score;
                if (score >= threshold) {
                    block_flag[out_idx] = 1u;
                    ++active_blocks;
                } else {
                    block_flag[out_idx] = 0u;
                }
                ++out_idx;
            } else {
                samples = h * w;

                size_t vl = __riscv_vsetvl_e32m1((size_t)w);
                int cols_vec = (int)vl * (w / (int)vl);
                vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

                for (int r = r0; r < r1; ++r) {
                    const float *row = src + r * stride;

                    for (int off = 0; off < cols_vec; off += (int)vl) {
                        int c = c0 + off;
                        vfloat32m1_t v = __riscv_vle32_v_f32m1(row + c, vl);
                        vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
                    }

                    for (int c = c0 + cols_vec; c < c1; ++c) {
                        acc_tail += row[c];
                    }
                }

                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl);
                __riscv_vse32_v_f32m1(&acc_vec, vsum, 1);

                float acc = acc_vec + acc_tail;
                float score = (samples > 0) ? (acc / (float)samples) : 0.0f;
                block_sum[out_idx] = score;
                if (score >= threshold) {
                    block_flag[out_idx] = 1u;
                    ++active_blocks;
                } else {
                    block_flag[out_idx] = 0u;
                }
                ++out_idx;
            }
        }
    }

    return active_blocks;
}
