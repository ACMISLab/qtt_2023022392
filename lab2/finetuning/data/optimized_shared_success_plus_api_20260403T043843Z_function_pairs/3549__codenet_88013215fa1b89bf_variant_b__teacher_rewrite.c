/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3549
 * Dataset record id: teacher::codenet_88013215fa1b89bf_variant_b::grounded_direct_v1
 * sample_id: codenet_88013215fa1b89bf_variant_b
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
int blocked_neighborhood_filter(const float *src, float *dst, int rows, int cols, int block_h, int block_w, float threshold) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    int hotspot_count = 0;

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

            for (int r = br; r < r_end; ++r) {
                int out_base = r * cols;

                for (int c = bc; c < c_end; ++c) {
                    float sum = 0.0f;
                    float weight_sum = 0.0f;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const float *row_ptr = src + rr * cols;

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            float w = (dr == 0 && dc == 0) ? 2.0f : 1.0f;
                            sum += row_ptr[cc] * w;
                            weight_sum += w;
                        }
                    }

                    float v = (weight_sum > 0.0f) ? (sum / weight_sum) : 0.0f;
                    dst[out_base + c] = v;
                    if (v > threshold) {
                        ++hotspot_count;
                    }
                }
            }
        }
    }

    return hotspot_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_neighborhood_filter(const float *src, float *dst, int rows, int cols, int block_h, int block_w, float threshold)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    int hotspot_count = 0;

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

            for (int r = br; r < r_end; ++r) {
                const int out_base = r * cols;

                if (r == 0 || r + 1 >= rows || cols < 3) {
                    for (int c = bc; c < c_end; ++c) {
                        float sum = 0.0f;
                        float weight_sum = 0.0f;

                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }

                            const float *row_ptr = src + rr * cols;

                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }

                                float w = (dr == 0 && dc == 0) ? 2.0f : 1.0f;
                                sum += row_ptr[cc] * w;
                                weight_sum += w;
                            }
                        }

                        float v = (weight_sum > 0.0f) ? (sum / weight_sum) : 0.0f;
                        dst[out_base + c] = v;
                        if (v > threshold) {
                            ++hotspot_count;
                        }
                    }
                    continue;
                }

                int vec_c_begin = bc;
                if (vec_c_begin < 1) {
                    vec_c_begin = 1;
                }
                int vec_c_end = c_end;
                if (vec_c_end > cols - 1) {
                    vec_c_end = cols - 1;
                }

                for (int c = bc; c < vec_c_begin; ++c) {
                    float sum = 0.0f;
                    float weight_sum = 0.0f;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const float *row_ptr = src + rr * cols;

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            float w = (dr == 0 && dc == 0) ? 2.0f : 1.0f;
                            sum += row_ptr[cc] * w;
                            weight_sum += w;
                        }
                    }

                    float v = (weight_sum > 0.0f) ? (sum / weight_sum) : 0.0f;
                    dst[out_base + c] = v;
                    if (v > threshold) {
                        ++hotspot_count;
                    }
                }

                for (int c = vec_c_end; c < c_end; ++c) {
                    float sum = 0.0f;
                    float weight_sum = 0.0f;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const float *row_ptr = src + rr * cols;

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            float w = (dr == 0 && dc == 0) ? 2.0f : 1.0f;
                            sum += row_ptr[cc] * w;
                            weight_sum += w;
                        }
                    }

                    float v = (weight_sum > 0.0f) ? (sum / weight_sum) : 0.0f;
                    dst[out_base + c] = v;
                    if (v > threshold) {
                        ++hotspot_count;
                    }
                }

                if (vec_c_begin >= vec_c_end) {
                    continue;
                }

                const float *top = src + (r - 1) * cols;
                const float *mid = src + r * cols;
                const float *bot = src + (r + 1) * cols;

                const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

                int c = vec_c_begin;
                while (c + (int)vlmax <= vec_c_end) {
                    const vfloat32m1_t t_l = __riscv_vle32_v_f32m1(top + c - 1, vlmax);
                    const vfloat32m1_t t_c = __riscv_vle32_v_f32m1(top + c, vlmax);
                    const vfloat32m1_t t_r = __riscv_vle32_v_f32m1(top + c + 1, vlmax);
                    const vfloat32m1_t m_l = __riscv_vle32_v_f32m1(mid + c - 1, vlmax);
                    const vfloat32m1_t m_c = __riscv_vle32_v_f32m1(mid + c, vlmax);
                    const vfloat32m1_t m_r = __riscv_vle32_v_f32m1(mid + c + 1, vlmax);
                    const vfloat32m1_t b_l = __riscv_vle32_v_f32m1(bot + c - 1, vlmax);
                    const vfloat32m1_t b_c = __riscv_vle32_v_f32m1(bot + c, vlmax);
                    const vfloat32m1_t b_r = __riscv_vle32_v_f32m1(bot + c + 1, vlmax);

                    vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(t_l, t_c, vlmax);
                    sum = __riscv_vfadd_vv_f32m1(sum, t_r, vlmax);
                    sum = __riscv_vfadd_vv_f32m1(sum, m_l, vlmax);
                    sum = __riscv_vfmacc_vf_f32m1(sum, 2.0f, m_c, vlmax);
                    sum = __riscv_vfadd_vv_f32m1(sum, m_r, vlmax);
                    sum = __riscv_vfadd_vv_f32m1(sum, b_l, vlmax);
                    sum = __riscv_vfadd_vv_f32m1(sum, b_c, vlmax);
                    sum = __riscv_vfadd_vv_f32m1(sum, b_r, vlmax);

                    const vfloat32m1_t v = __riscv_vfmul_vf_f32m1(sum, 0.1f, vlmax);
                    __riscv_vse32_v_f32m1(dst + out_base + c, v, vlmax);

                    const vbool32_t m_hot = __riscv_vmfgt_vf_f32m1_b32(v, threshold, vlmax);
                    vcnt = __riscv_vadd_vv_i32m1_m(m_hot, vcnt, vone, vlmax);

                    c += (int)vlmax;
                }

                if (c != vec_c_begin) {
                    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
                    hotspot_count += (int)__riscv_vmv_x_s_i32m1_i32(vred);
                }

                for (; c < vec_c_end; ++c) {
                    const float sum = top[c - 1] + top[c] + top[c + 1] + mid[c - 1] + (2.0f * mid[c]) + mid[c + 1] +
                                      bot[c - 1] + bot[c] + bot[c + 1];
                    const float v = sum * 0.1f;
                    dst[out_base + c] = v;
                    if (v > threshold) {
                        ++hotspot_count;
                    }
                }
            }
        }
    }

    return hotspot_count;
}
