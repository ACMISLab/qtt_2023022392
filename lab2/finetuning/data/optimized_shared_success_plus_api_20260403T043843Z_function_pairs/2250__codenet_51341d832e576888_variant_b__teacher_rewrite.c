/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2250
 * Dataset record id: teacher::codenet_51341d832e576888_variant_b::grounded_direct_v1
 * sample_id: codenet_51341d832e576888_variant_b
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
void fuse_dual_matrix_neighborhood(const float *m1, const float *m2, int rows, int cols, float *out_map)
{
    if (!m1 || !m2 || !out_map || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    float ref_mean = 0.0f;
    for (int i = 0; i < total; ++i) {
        ref_mean += m1[i];
    }
    ref_mean /= (float)total;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float s1_mean = 0.0f, s2_mean = 0.0f;
            float s1_var = 0.0f, s2_var = 0.0f;
            float diff_acc = 0.0f;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_off = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int idx = row_off + cc;
                    s1_mean += m1[idx];
                    s2_mean += m2[idx];
                    ++count;
                }
            }

            if (count == 0) {
                out_map[r * cols + c] = 0.0f;
                continue;
            }

            s1_mean /= (float)count;
            s2_mean /= (float)count;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_off = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int idx = row_off + cc;
                    float d1 = m1[idx] - s1_mean;
                    float d2 = m2[idx] - s2_mean;
                    s1_var += d1 * d1;
                    s2_var += d2 * d2;
                    diff_acc += (m1[idx] - m2[idx]);
                }
            }

            s1_var /= (float)count;
            s2_var /= (float)count;

            float center_bias = m1[r * cols + c] - ref_mean;
            if (center_bias < 0.0f) {
                center_bias = -center_bias;
            }

            out_map[r * cols + c] =
                (s1_mean - s2_mean) +
                (diff_acc / (float)count) / (s1_var + s2_var + 1e-6f) +
                0.05f * center_bias;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fuse_dual_matrix_neighborhood(const float *m1, const float *m2, int rows, int cols, float *out_map)
{
    if (!m1 || !m2 || !out_map || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    float ref_mean;
    {
        int i = 0;
        size_t vl = __riscv_vsetvl_e32m1((size_t)total);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        while (i + (int)vl <= total) {
            vfloat32m1_t v = __riscv_vle32_v_f32m1(m1 + i, vl);
            vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
            i += (int)vl;
        }
        int remaining = total - i;
        if (remaining > 0) {
            size_t vl_tail = __riscv_vsetvl_e32m1((size_t)remaining);
            vfloat32m1_t v = __riscv_vle32_v_f32m1(m1 + i, vl_tail);
            vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl_tail);
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl);
        float ref_sum = __riscv_vfmv_f_s_f32m1_f32(vred);
        ref_mean = ref_sum / (float)total;
    }

    const float inv9 = 1.0f / 9.0f;
    const float eps = 1e-6f;

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                float s1_mean = 0.0f, s2_mean = 0.0f;
                float s1_var = 0.0f, s2_var = 0.0f;
                float diff_acc = 0.0f;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_off = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int idx = row_off + cc;
                        s1_mean += m1[idx];
                        s2_mean += m2[idx];
                        ++count;
                    }
                }

                if (count == 0) {
                    out_map[r * cols + c] = 0.0f;
                    continue;
                }

                s1_mean /= (float)count;
                s2_mean /= (float)count;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_off = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int idx = row_off + cc;
                        float d1 = m1[idx] - s1_mean;
                        float d2 = m2[idx] - s2_mean;
                        s1_var += d1 * d1;
                        s2_var += d2 * d2;
                        diff_acc += (m1[idx] - m2[idx]);
                    }
                }

                s1_var /= (float)count;
                s2_var /= (float)count;

                float center_bias = m1[r * cols + c] - ref_mean;
                if (center_bias < 0.0f) {
                    center_bias = -center_bias;
                }

                out_map[r * cols + c] =
                    (s1_mean - s2_mean) +
                    (diff_acc / (float)count) / (s1_var + s2_var + eps) +
                    0.05f * center_bias;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        float s1_mean = 0.0f, s2_mean = 0.0f;
        float s1_var = 0.0f, s2_var = 0.0f;
        float diff_acc = 0.0f;
        int count = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = 0 + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            int row_off = rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int idx = row_off + cc;
                s1_mean += m1[idx];
                s2_mean += m2[idx];
                ++count;
            }
        }

        if (count == 0) {
            out_map[c] = 0.0f;
            continue;
        }

        s1_mean /= (float)count;
        s2_mean /= (float)count;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = 0 + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            int row_off = rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int idx = row_off + cc;
                float d1 = m1[idx] - s1_mean;
                float d2 = m2[idx] - s2_mean;
                s1_var += d1 * d1;
                s2_var += d2 * d2;
                diff_acc += (m1[idx] - m2[idx]);
            }
        }

        s1_var /= (float)count;
        s2_var /= (float)count;

        float center_bias = m1[c] - ref_mean;
        if (center_bias < 0.0f) {
            center_bias = -center_bias;
        }

        out_map[c] =
            (s1_mean - s2_mean) +
            (diff_acc / (float)count) / (s1_var + s2_var + eps) +
            0.05f * center_bias;
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            float s1_mean = 0.0f, s2_mean = 0.0f;
            float s1_var = 0.0f, s2_var = 0.0f;
            float diff_acc = 0.0f;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_off = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int idx = row_off + cc;
                    s1_mean += m1[idx];
                    s2_mean += m2[idx];
                    ++count;
                }
            }

            if (count == 0) {
                out_map[r * cols] = 0.0f;
            } else {
                s1_mean /= (float)count;
                s2_mean /= (float)count;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_off = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int idx = row_off + cc;
                        float d1 = m1[idx] - s1_mean;
                        float d2 = m2[idx] - s2_mean;
                        s1_var += d1 * d1;
                        s2_var += d2 * d2;
                        diff_acc += (m1[idx] - m2[idx]);
                    }
                }

                s1_var /= (float)count;
                s2_var /= (float)count;

                float center_bias = m1[r * cols] - ref_mean;
                if (center_bias < 0.0f) {
                    center_bias = -center_bias;
                }

                out_map[r * cols] =
                    (s1_mean - s2_mean) +
                    (diff_acc / (float)count) / (s1_var + s2_var + eps) +
                    0.05f * center_bias;
            }
        }

        int c = 1;
        const int c_end = cols - 1;
        while (c < c_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

            const float *m1_r0 = m1 + (r - 1) * cols + c;
            const float *m1_r1 = m1 + r * cols + c;
            const float *m1_r2 = m1 + (r + 1) * cols + c;
            const float *m2_r0 = m2 + (r - 1) * cols + c;
            const float *m2_r1 = m2 + r * cols + c;
            const float *m2_r2 = m2 + (r + 1) * cols + c;

            vfloat32m1_t a00 = __riscv_vle32_v_f32m1(m1_r0 - 1, vl);
            vfloat32m1_t a01 = __riscv_vle32_v_f32m1(m1_r0, vl);
            vfloat32m1_t a02 = __riscv_vle32_v_f32m1(m1_r0 + 1, vl);
            vfloat32m1_t a10 = __riscv_vle32_v_f32m1(m1_r1 - 1, vl);
            vfloat32m1_t a11 = __riscv_vle32_v_f32m1(m1_r1, vl);
            vfloat32m1_t a12 = __riscv_vle32_v_f32m1(m1_r1 + 1, vl);
            vfloat32m1_t a20 = __riscv_vle32_v_f32m1(m1_r2 - 1, vl);
            vfloat32m1_t a21 = __riscv_vle32_v_f32m1(m1_r2, vl);
            vfloat32m1_t a22 = __riscv_vle32_v_f32m1(m1_r2 + 1, vl);

            vfloat32m1_t b00 = __riscv_vle32_v_f32m1(m2_r0 - 1, vl);
            vfloat32m1_t b01 = __riscv_vle32_v_f32m1(m2_r0, vl);
            vfloat32m1_t b02 = __riscv_vle32_v_f32m1(m2_r0 + 1, vl);
            vfloat32m1_t b10 = __riscv_vle32_v_f32m1(m2_r1 - 1, vl);
            vfloat32m1_t b11 = __riscv_vle32_v_f32m1(m2_r1, vl);
            vfloat32m1_t b12 = __riscv_vle32_v_f32m1(m2_r1 + 1, vl);
            vfloat32m1_t b20 = __riscv_vle32_v_f32m1(m2_r2 - 1, vl);
            vfloat32m1_t b21 = __riscv_vle32_v_f32m1(m2_r2, vl);
            vfloat32m1_t b22 = __riscv_vle32_v_f32m1(m2_r2 + 1, vl);

            vfloat32m1_t sum1 = __riscv_vfadd_vv_f32m1(a00, a01, vl);
            sum1 = __riscv_vfadd_vv_f32m1(sum1, a02, vl);
            sum1 = __riscv_vfadd_vv_f32m1(sum1, a10, vl);
            sum1 = __riscv_vfadd_vv_f32m1(sum1, a11, vl);
            sum1 = __riscv_vfadd_vv_f32m1(sum1, a12, vl);
            sum1 = __riscv_vfadd_vv_f32m1(sum1, a20, vl);
            sum1 = __riscv_vfadd_vv_f32m1(sum1, a21, vl);
            sum1 = __riscv_vfadd_vv_f32m1(sum1, a22, vl);

            vfloat32m1_t sum2 = __riscv_vfadd_vv_f32m1(b00, b01, vl);
            sum2 = __riscv_vfadd_vv_f32m1(sum2, b02, vl);
            sum2 = __riscv_vfadd_vv_f32m1(sum2, b10, vl);
            sum2 = __riscv_vfadd_vv_f32m1(sum2, b11, vl);
            sum2 = __riscv_vfadd_vv_f32m1(sum2, b12, vl);
            sum2 = __riscv_vfadd_vv_f32m1(sum2, b20, vl);
            sum2 = __riscv_vfadd_vv_f32m1(sum2, b21, vl);
            sum2 = __riscv_vfadd_vv_f32m1(sum2, b22, vl);

            vfloat32m1_t mean1 = __riscv_vfmul_vf_f32m1(sum1, inv9, vl);
            vfloat32m1_t mean2 = __riscv_vfmul_vf_f32m1(sum2, inv9, vl);
            vfloat32m1_t mean_diff = __riscv_vfsub_vv_f32m1(mean1, mean2, vl);

            vfloat32m1_t diff = __riscv_vfsub_vv_f32m1(a00, b00, vl);
            diff = __riscv_vfadd_vv_f32m1(diff, __riscv_vfsub_vv_f32m1(a01, b01, vl), vl);
            diff = __riscv_vfadd_vv_f32m1(diff, __riscv_vfsub_vv_f32m1(a02, b02, vl), vl);
            diff = __riscv_vfadd_vv_f32m1(diff, __riscv_vfsub_vv_f32m1(a10, b10, vl), vl);
            diff = __riscv_vfadd_vv_f32m1(diff, __riscv_vfsub_vv_f32m1(a11, b11, vl), vl);
            diff = __riscv_vfadd_vv_f32m1(diff, __riscv_vfsub_vv_f32m1(a12, b12, vl), vl);
            diff = __riscv_vfadd_vv_f32m1(diff, __riscv_vfsub_vv_f32m1(a20, b20, vl), vl);
            diff = __riscv_vfadd_vv_f32m1(diff, __riscv_vfsub_vv_f32m1(a21, b21, vl), vl);
            diff = __riscv_vfadd_vv_f32m1(diff, __riscv_vfsub_vv_f32m1(a22, b22, vl), vl);
            vfloat32m1_t diff_mean = __riscv_vfmul_vf_f32m1(diff, inv9, vl);

            vfloat32m1_t var1 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t d = __riscv_vfsub_vv_f32m1(a00, mean1, vl);
            var1 = __riscv_vfadd_vv_f32m1(var1, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(a01, mean1, vl);
            var1 = __riscv_vfadd_vv_f32m1(var1, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(a02, mean1, vl);
            var1 = __riscv_vfadd_vv_f32m1(var1, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(a10, mean1, vl);
            var1 = __riscv_vfadd_vv_f32m1(var1, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(a11, mean1, vl);
            var1 = __riscv_vfadd_vv_f32m1(var1, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(a12, mean1, vl);
            var1 = __riscv_vfadd_vv_f32m1(var1, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(a20, mean1, vl);
            var1 = __riscv_vfadd_vv_f32m1(var1, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(a21, mean1, vl);
            var1 = __riscv_vfadd_vv_f32m1(var1, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(a22, mean1, vl);
            var1 = __riscv_vfadd_vv_f32m1(var1, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            var1 = __riscv_vfmul_vf_f32m1(var1, inv9, vl);

            vfloat32m1_t var2 = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            d = __riscv_vfsub_vv_f32m1(b00, mean2, vl);
            var2 = __riscv_vfadd_vv_f32m1(var2, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(b01, mean2, vl);
            var2 = __riscv_vfadd_vv_f32m1(var2, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(b02, mean2, vl);
            var2 = __riscv_vfadd_vv_f32m1(var2, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(b10, mean2, vl);
            var2 = __riscv_vfadd_vv_f32m1(var2, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(b11, mean2, vl);
            var2 = __riscv_vfadd_vv_f32m1(var2, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(b12, mean2, vl);
            var2 = __riscv_vfadd_vv_f32m1(var2, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(b20, mean2, vl);
            var2 = __riscv_vfadd_vv_f32m1(var2, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(b21, mean2, vl);
            var2 = __riscv_vfadd_vv_f32m1(var2, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            d = __riscv_vfsub_vv_f32m1(b22, mean2, vl);
            var2 = __riscv_vfadd_vv_f32m1(var2, __riscv_vfmul_vv_f32m1(d, d, vl), vl);
            var2 = __riscv_vfmul_vf_f32m1(var2, inv9, vl);

            vfloat32m1_t denom = __riscv_vfadd_vv_f32m1(var1, var2, vl);
            denom = __riscv_vfadd_vv_f32m1(denom, __riscv_vfmv_v_f_f32m1(eps, vl), vl);
            vfloat32m1_t term2 = __riscv_vfdiv_vv_f32m1(diff_mean, denom, vl);

            vfloat32m1_t vbias = __riscv_vfsub_vv_f32m1(a11, __riscv_vfmv_v_f_f32m1(ref_mean, vl), vl);
            vfloat32m1_t abs_bias = __riscv_vfsgnjx_vv_f32m1(vbias, vbias, vl);
            vfloat32m1_t bias_term = __riscv_vfmul_vf_f32m1(abs_bias, 0.05f, vl);

            vfloat32m1_t outv = __riscv_vfadd_vv_f32m1(mean_diff, term2, vl);
            outv = __riscv_vfadd_vv_f32m1(outv, bias_term, vl);
            __riscv_vse32_v_f32m1(out_map + r * cols + c, outv, vl);

            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            float s1_mean = 0.0f, s2_mean = 0.0f;
            float s1_var = 0.0f, s2_var = 0.0f;
            float diff_acc = 0.0f;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_off = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_last + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int idx = row_off + cc;
                    s1_mean += m1[idx];
                    s2_mean += m2[idx];
                    ++count;
                }
            }

            if (count == 0) {
                out_map[r * cols + c_last] = 0.0f;
            } else {
                s1_mean /= (float)count;
                s2_mean /= (float)count;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_off = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c_last + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int idx = row_off + cc;
                        float d1 = m1[idx] - s1_mean;
                        float d2 = m2[idx] - s2_mean;
                        s1_var += d1 * d1;
                        s2_var += d2 * d2;
                        diff_acc += (m1[idx] - m2[idx]);
                    }
                }

                s1_var /= (float)count;
                s2_var /= (float)count;

                float center_bias = m1[r * cols + c_last] - ref_mean;
                if (center_bias < 0.0f) {
                    center_bias = -center_bias;
                }

                out_map[r * cols + c_last] =
                    (s1_mean - s2_mean) +
                    (diff_acc / (float)count) / (s1_var + s2_var + eps) +
                    0.05f * center_bias;
            }
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            float s1_mean = 0.0f, s2_mean = 0.0f;
            float s1_var = 0.0f, s2_var = 0.0f;
            float diff_acc = 0.0f;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_off = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int idx = row_off + cc;
                    s1_mean += m1[idx];
                    s2_mean += m2[idx];
                    ++count;
                }
            }

            if (count == 0) {
                out_map[r * cols + c] = 0.0f;
                continue;
            }

            s1_mean /= (float)count;
            s2_mean /= (float)count;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_off = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int idx = row_off + cc;
                    float d1 = m1[idx] - s1_mean;
                    float d2 = m2[idx] - s2_mean;
                    s1_var += d1 * d1;
                    s2_var += d2 * d2;
                    diff_acc += (m1[idx] - m2[idx]);
                }
            }

            s1_var /= (float)count;
            s2_var /= (float)count;

            float center_bias = m1[r * cols + c] - ref_mean;
            if (center_bias < 0.0f) {
                center_bias = -center_bias;
            }

            out_map[r * cols + c] =
                (s1_mean - s2_mean) +
                (diff_acc / (float)count) / (s1_var + s2_var + eps) +
                0.05f * center_bias;
        }
    }
}
