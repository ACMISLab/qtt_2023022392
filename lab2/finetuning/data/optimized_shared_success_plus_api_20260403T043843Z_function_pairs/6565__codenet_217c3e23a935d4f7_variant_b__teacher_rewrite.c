/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6565
 * Dataset record id: teacher::codenet_217c3e23a935d4f7_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_217c3e23a935d4f7_variant_b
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
void refine_blocked_field(const float *src, float *dst, int rows, int cols,
                          int top, int left, int bottom, int right, int block_size)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (top < 0) {
        top = 0;
    }
    if (left < 0) {
        left = 0;
    }
    if (bottom > rows) {
        bottom = rows;
    }
    if (right > cols) {
        right = cols;
    }
    if (top >= bottom || left >= right) {
        return;
    }

    int blk = block_size > 0 ? block_size : 1;
    int h = bottom - top;
    int w = right - left;

    if (h > blk * 2 || w > blk * 2) {
        int mid_r = top + h / 2;
        int mid_c = left + w / 2;

        refine_blocked_field(src, dst, rows, cols, top, left, mid_r, mid_c, blk);
        refine_blocked_field(src, dst, rows, cols, top, mid_c, mid_r, right, blk);
        refine_blocked_field(src, dst, rows, cols, mid_r, left, bottom, mid_c, blk);
        refine_blocked_field(src, dst, rows, cols, mid_r, mid_c, bottom, right, blk);
    }

    for (int r = top; r < bottom; ++r) {
        int row_base = r * cols;
        for (int c = left; c < right; ++c) {
            float center = src[row_base + c];
            float sum = 0.0f;
            int count = 0;
            int stronger_neighbor = 0;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int nbr_base = rr * cols;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    float v = src[nbr_base + cc];
                    sum += v;
                    ++count;
                    if ((rr != r || cc != c) && v > center) {
                        stronger_neighbor = 1;
                    }
                }
            }

            float local_mean = count > 0 ? (sum / (float)count) : center;
            int block_r = (r - top) / blk;
            int block_c = (c - left) / blk;
            float checker = ((block_r + block_c) & 1) ? 1.03f : 0.97f;

            float updated = center * 0.70f + local_mean * 0.30f;
            if (!stronger_neighbor) {
                updated *= 0.92f;
            }

            dst[row_base + c] = updated * checker;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void refine_blocked_field(const float *src, float *dst, int rows, int cols, int top, int left, int bottom, int right, int block_size)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (top < 0) {
        top = 0;
    }
    if (left < 0) {
        left = 0;
    }
    if (bottom > rows) {
        bottom = rows;
    }
    if (right > cols) {
        right = cols;
    }
    if (top >= bottom || left >= right) {
        return;
    }

    int blk = block_size > 0 ? block_size : 1;
    int h = bottom - top;
    int w = right - left;

    if (h > blk * 2 || w > blk * 2) {
        int mid_r = top + h / 2;
        int mid_c = left + w / 2;

        refine_blocked_field(src, dst, rows, cols, top, left, mid_r, mid_c, blk);
        refine_blocked_field(src, dst, rows, cols, top, mid_c, mid_r, right, blk);
        refine_blocked_field(src, dst, rows, cols, mid_r, left, bottom, mid_c, blk);
        refine_blocked_field(src, dst, rows, cols, mid_r, mid_c, bottom, right, blk);
    }

    for (int r = top; r < bottom; ++r) {
        int row_base = r * cols;
        int block_r = (r - top) / blk;

        int vec_start = left;
        int vec_end = left;
        if (r > 0 && r < rows - 1) {
            vec_start = left > 1 ? left : 1;
            vec_end = right < (cols - 1) ? right : (cols - 1);
            if (vec_start > vec_end) {
                vec_start = vec_end;
            }
        }

        int c = left;

        for (; c < vec_start; ++c) {
            float center = src[row_base + c];
            float sum = 0.0f;
            int count = 0;
            int stronger_neighbor = 0;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int nbr_base = rr * cols;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    float v = src[nbr_base + cc];
                    sum += v;
                    ++count;
                    if ((rr != r || cc != c) && v > center) {
                        stronger_neighbor = 1;
                    }
                }
            }

            float local_mean = count > 0 ? (sum / (float)count) : center;
            int block_c = (c - left) / blk;
            float checker = ((block_r + block_c) & 1) ? 1.03f : 0.97f;

            float updated = center * 0.70f + local_mean * 0.30f;
            if (!stronger_neighbor) {
                updated *= 0.92f;
            }

            dst[row_base + c] = updated * checker;
        }

        while (c < vec_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

            const float *row_0 = src + row_base + c;
            const float *row_m1 = row_0 - cols;
            const float *row_p1 = row_0 + cols;

            vfloat32m1_t center_v = __riscv_vle32_v_f32m1(row_0, vl);

            vfloat32m1_t t_l = __riscv_vle32_v_f32m1(row_m1 - 1, vl);
            vfloat32m1_t t_c = __riscv_vle32_v_f32m1(row_m1, vl);
            vfloat32m1_t t_r = __riscv_vle32_v_f32m1(row_m1 + 1, vl);
            vfloat32m1_t m_l = __riscv_vle32_v_f32m1(row_0 - 1, vl);
            vfloat32m1_t m_r = __riscv_vle32_v_f32m1(row_0 + 1, vl);
            vfloat32m1_t b_l = __riscv_vle32_v_f32m1(row_p1 - 1, vl);
            vfloat32m1_t b_c = __riscv_vle32_v_f32m1(row_p1, vl);
            vfloat32m1_t b_r = __riscv_vle32_v_f32m1(row_p1 + 1, vl);

            vfloat32m1_t sum_v = __riscv_vfadd_vv_f32m1(t_l, t_c, vl);
            sum_v = __riscv_vfadd_vv_f32m1(sum_v, t_r, vl);
            sum_v = __riscv_vfadd_vv_f32m1(sum_v, m_l, vl);
            sum_v = __riscv_vfadd_vv_f32m1(sum_v, center_v, vl);
            sum_v = __riscv_vfadd_vv_f32m1(sum_v, m_r, vl);
            sum_v = __riscv_vfadd_vv_f32m1(sum_v, b_l, vl);
            sum_v = __riscv_vfadd_vv_f32m1(sum_v, b_c, vl);
            sum_v = __riscv_vfadd_vv_f32m1(sum_v, b_r, vl);

            vfloat32m1_t max_v = __riscv_vfmax_vv_f32m1(t_l, t_c, vl);
            max_v = __riscv_vfmax_vv_f32m1(max_v, t_r, vl);
            max_v = __riscv_vfmax_vv_f32m1(max_v, m_l, vl);
            max_v = __riscv_vfmax_vv_f32m1(max_v, m_r, vl);
            max_v = __riscv_vfmax_vv_f32m1(max_v, b_l, vl);
            max_v = __riscv_vfmax_vv_f32m1(max_v, b_c, vl);
            max_v = __riscv_vfmax_vv_f32m1(max_v, b_r, vl);

            vfloat32m1_t updated_v = __riscv_vfmul_vf_f32m1(center_v, 0.70f, vl);
            updated_v = __riscv_vfadd_vv_f32m1(updated_v, __riscv_vfmul_vf_f32m1(sum_v, 0.30f / 9.0f, vl), vl);

            vbool32_t no_stronger = __riscv_vmfle_vv_f32m1_b32(max_v, center_v, vl);
            updated_v = __riscv_vfmul_vf_f32m1_m(no_stronger, updated_v, 0.92f, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t col_rel = __riscv_vadd_vx_u32m1(vid, (uint32_t)(c - left), vl);
            vuint32m1_t block_c = __riscv_vdivu_vx_u32m1(col_rel, (uint32_t)blk, vl);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(__riscv_vadd_vx_u32m1(block_c, (uint32_t)block_r, vl), 1u, vl);
            vfloat32m1_t parity_f = __riscv_vfcvt_f_xu_v_f32m1(parity, vl);
            vfloat32m1_t checker_v = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(parity_f, 0.06f, vl), 0.97f, vl);

            updated_v = __riscv_vfmul_vv_f32m1(updated_v, checker_v, vl);
            __riscv_vse32_v_f32m1(dst + row_base + c, updated_v, vl);

            c += (int)vl;
        }

        for (; c < right; ++c) {
            float center = src[row_base + c];
            float sum = 0.0f;
            int count = 0;
            int stronger_neighbor = 0;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int nbr_base = rr * cols;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    float v = src[nbr_base + cc];
                    sum += v;
                    ++count;
                    if ((rr != r || cc != c) && v > center) {
                        stronger_neighbor = 1;
                    }
                }
            }

            float local_mean = count > 0 ? (sum / (float)count) : center;
            int block_c = (c - left) / blk;
            float checker = ((block_r + block_c) & 1) ? 1.03f : 0.97f;

            float updated = center * 0.70f + local_mean * 0.30f;
            if (!stronger_neighbor) {
                updated *= 0.92f;
            }

            dst[row_base + c] = updated * checker;
        }
    }
}
