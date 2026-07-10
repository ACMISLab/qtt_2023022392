/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2292
 * Dataset record id: teacher::codenet_52d8e3563eac442e_variant_b::grounded_direct_v1
 * sample_id: codenet_52d8e3563eac442e_variant_b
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
void compute_blocked_neighbor_average(const float *input, float *output, int rows, int cols, int stride)
{
    float kernel[9];
    for (int i = 0; i < 9; ++i) {
        kernel[i] = 1.0f;
    }

    if (!input || !output || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const float *src_row = input + r * stride;
        float *dst_row = output + r * stride;
        for (int c = 0; c < cols; ++c) {
            dst_row[c] = src_row[c];
        }
    }

    for (int br = 1; br < rows - 1; br += 2) {
        int r_end = br + 2;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    float acc = 0.0f;
                    int k = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        const float *nrow = input + (r + dr) * stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            acc += nrow[c + dc] * kernel[k++];
                        }
                    }
                    output[r * stride + c] = acc / 9.0f;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_blocked_neighbor_average(const float *input, float *output, int rows, int cols, int stride)
{
    if (!input || !output || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    if (input == output) {
        for (int br = 1; br < rows - 1; br += 2) {
            int r_end = br + 2;
            if (r_end > rows - 1) {
                r_end = rows - 1;
            }

            for (int bc = 1; bc < cols - 1; bc += 2) {
                int c_end = bc + 2;
                if (c_end > cols - 1) {
                    c_end = cols - 1;
                }

                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        const float *nrow0 = input + (r - 1) * stride;
                        const float *nrow1 = input + r * stride;
                        const float *nrow2 = input + (r + 1) * stride;
                        float acc = 0.0f;
                        acc += nrow0[c - 1];
                        acc += nrow0[c];
                        acc += nrow0[c + 1];
                        acc += nrow1[c - 1];
                        acc += nrow1[c];
                        acc += nrow1[c + 1];
                        acc += nrow2[c - 1];
                        acc += nrow2[c];
                        acc += nrow2[c + 1];
                        output[r * stride + c] = acc * (1.0f / 9.0f);
                    }
                }
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const float *src_row = input + r * stride;
        float *dst_row = output + r * stride;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src_row + c, vl);
            __riscv_vse32_v_f32m1(dst_row + c, v, vl);
            c += (int)vl;
        }
    }

    if (rows <= 2 || cols <= 2) {
        return;
    }

    const float inv9 = 1.0f / 9.0f;
    for (int r = 1; r < rows - 1; ++r) {
        const float *up = input + (r - 1) * stride;
        const float *mid = input + r * stride;
        const float *down = input + (r + 1) * stride;
        float *dst = output + r * stride;

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vfloat32m1_t u0 = __riscv_vle32_v_f32m1(up + c - 1, vl);
            vfloat32m1_t u1 = __riscv_vle32_v_f32m1(up + c, vl);
            vfloat32m1_t u2 = __riscv_vle32_v_f32m1(up + c + 1, vl);

            vfloat32m1_t m0 = __riscv_vle32_v_f32m1(mid + c - 1, vl);
            vfloat32m1_t m1 = __riscv_vle32_v_f32m1(mid + c, vl);
            vfloat32m1_t m2 = __riscv_vle32_v_f32m1(mid + c + 1, vl);

            vfloat32m1_t d0 = __riscv_vle32_v_f32m1(down + c - 1, vl);
            vfloat32m1_t d1 = __riscv_vle32_v_f32m1(down + c, vl);
            vfloat32m1_t d2 = __riscv_vle32_v_f32m1(down + c + 1, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(u0, u1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, u2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, m2, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, d2, vl);

            vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
            __riscv_vse32_v_f32m1(dst + c, avg, vl);

            c += (int)vl;
        }
    }
}
