/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1404
 * Dataset record id: teacher::codenet_3270945fdbd10dfb_variant_b::grounded_direct_v1
 * sample_id: codenet_3270945fdbd10dfb_variant_b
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
void compute_blocked_neighbor_mix(const float *src, const float *bias, float *dst, int rows, int cols, int stride)
{
    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                const float *bias_row = bias + r * stride;
                float *dst_row = dst + r * stride;
                for (int c = bc; c < c_end; ++c) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const float *nbr_row = src + rr * stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += nbr_row[cc];
                            ++count;
                        }
                    }
                    dst_row[c] = sum / (float)count + 0.5f * bias_row[c] + (float)(c + 1);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_blocked_neighbor_mix(const float *src, const float *bias, float *dst, int rows, int cols, int stride)
{
    const int block = 8;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid_full = __riscv_vid_v_u32m1(vlmax);

    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                const float *bias_row = bias + (ptrdiff_t)r * (ptrdiff_t)stride;
                float *dst_row = dst + (ptrdiff_t)r * (ptrdiff_t)stride;

                if (rows < 3 || cols < 3 || r == 0 || r == rows - 1) {
                    for (int c = bc; c < c_end; ++c) {
                        float sum = 0.0f;
                        int count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            const float *nbr_row = src + (ptrdiff_t)rr * (ptrdiff_t)stride;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) continue;
                                sum += nbr_row[cc];
                                ++count;
                            }
                        }
                        dst_row[c] = sum / (float)count + 0.5f * bias_row[c] + (float)(c + 1);
                    }
                    continue;
                }

                const float *row_m1 = src + (ptrdiff_t)(r - 1) * (ptrdiff_t)stride;
                const float *row_0  = src + (ptrdiff_t)r * (ptrdiff_t)stride;
                const float *row_p1 = src + (ptrdiff_t)(r + 1) * (ptrdiff_t)stride;

                int c = bc;

                for (; c < c_end && (c == 0 || c == cols - 1); ++c) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;
                        const float *nbr_row = src + (ptrdiff_t)rr * (ptrdiff_t)stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) continue;
                            sum += nbr_row[cc];
                            ++count;
                        }
                    }
                    dst_row[c] = sum / (float)count + 0.5f * bias_row[c] + (float)(c + 1);
                }

                int vec_end = c_end;
                if (vec_end > cols - 1) vec_end = cols - 1;

                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                    vfloat32m1_t a0 = __riscv_vle32_v_f32m1(row_m1 + (ptrdiff_t)c - 1, vl);
                    vfloat32m1_t a1 = __riscv_vle32_v_f32m1(row_m1 + (ptrdiff_t)c,     vl);
                    vfloat32m1_t a2 = __riscv_vle32_v_f32m1(row_m1 + (ptrdiff_t)c + 1, vl);

                    vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_0 + (ptrdiff_t)c - 1, vl);
                    vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_0 + (ptrdiff_t)c,     vl);
                    vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_0 + (ptrdiff_t)c + 1, vl);

                    vfloat32m1_t d0 = __riscv_vle32_v_f32m1(row_p1 + (ptrdiff_t)c - 1, vl);
                    vfloat32m1_t d1 = __riscv_vle32_v_f32m1(row_p1 + (ptrdiff_t)c,     vl);
                    vfloat32m1_t d2 = __riscv_vle32_v_f32m1(row_p1 + (ptrdiff_t)c + 1, vl);

                    vfloat32m1_t sum = a0;
                    sum = __riscv_vfadd_vv_f32m1(sum, a1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, a2, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, d0, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, d1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, d2, vl);

                    vfloat32m1_t avg = __riscv_vfdiv_vf_f32m1(sum, 9.0f, vl);

                    vfloat32m1_t biasv = __riscv_vle32_v_f32m1(bias_row + (ptrdiff_t)c, vl);
                    vfloat32m1_t bias_term = __riscv_vfmul_vf_f32m1(biasv, 0.5f, vl);

                    vuint32m1_t cidx = __riscv_vadd_vx_u32m1(vid_full, (uint32_t)(c + 1), vl);
                    vfloat32m1_t ramp = __riscv_vfcvt_f_xu_v_f32m1(cidx, vl);

                    vfloat32m1_t out = __riscv_vfadd_vv_f32m1(avg, bias_term, vl);
                    out = __riscv_vfadd_vv_f32m1(out, ramp, vl);

                    __riscv_vse32_v_f32m1(dst_row + (ptrdiff_t)c, out, vl);
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) continue;
                        const float *nbr_row = src + (ptrdiff_t)rr * (ptrdiff_t)stride;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) continue;
                            sum += nbr_row[cc];
                            ++count;
                        }
                    }
                    dst_row[c] = sum / (float)count + 0.5f * bias_row[c] + (float)(c + 1);
                }
            }
        }
    }
}
