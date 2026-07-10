/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6440
 * Dataset record id: teacher::codenet_8752ec6f607c6b65_variant_b::spill_safe_v1
 * sample_id: codenet_8752ec6f607c6b65_variant_b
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
void fold_split_neighborhood(const float *src, float *dst, int rows, int cols, int stride)
{
    int slow = 0;
    int fast = 0;
    int r;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    while (fast + 1 < rows) {
        slow += 1;
        fast += 2;
    }
    if (fast < rows) {
        slow += 1;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            float sum = 0.0f;
            int count = 0;
            int rr = r - 1;

            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += src[rr * stride + cc];
                            count += 1;
                        }
                        cc += 1;
                    }
                }
                rr += 1;
            }

            {
                int paired_row = r + slow;
                if (paired_row >= rows) {
                    paired_row -= rows;
                }
                sum += src[paired_row * stride + c];
                count += 1;
            }

            dst[r * stride + c] = sum / (float)count;
            c += 1;
        }
        r += 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fold_split_neighborhood(const float *src, float *dst, int rows, int cols, int stride)
{
    int slow;
    int r;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    slow = (rows + 1) >> 1;

    for (r = 0; r < rows; ++r) {
        int paired_row = r + slow;
        const float *row_prev = (r > 0) ? (src + (r - 1) * stride) : (const float *)0;
        const float *row_cur = src + r * stride;
        const float *row_next = (r + 1 < rows) ? (src + (r + 1) * stride) : (const float *)0;
        const float *row_pair;
        float *drow = dst + r * stride;

        if (paired_row >= rows) {
            paired_row -= rows;
        }
        row_pair = src + paired_row * stride;

        if (cols == 1) {
            float sum = 0.0f;
            int count = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = 0 - 1;
                    while (cc <= 0 + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += src[rr * stride + cc];
                            count += 1;
                        }
                        cc += 1;
                    }
                }
                rr += 1;
            }
            sum += src[paired_row * stride + 0];
            count += 1;
            drow[0] = sum / (float)count;
            continue;
        }

        {
            int c = 0;
            float sum = 0.0f;
            int count = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += src[rr * stride + cc];
                            count += 1;
                        }
                        cc += 1;
                    }
                }
                rr += 1;
            }
            sum += src[paired_row * stride + c];
            count += 1;
            drow[c] = sum / (float)count;
        }

        if (cols > 2) {
            int c = 1;
            int end = cols - 1;
            int count = 4 + (row_prev ? 3 : 0) + (row_next ? 3 : 0);
            float inv_count = 1.0f / (float)count;

            while (c < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));
                vfloat32m1_t sumv;
                vfloat32m1_t tv;

                sumv = __riscv_vle32_v_f32m1(row_cur + c - 1, vl);
                tv = __riscv_vle32_v_f32m1(row_cur + c, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, tv, vl);
                tv = __riscv_vle32_v_f32m1(row_cur + c + 1, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, tv, vl);

                if (row_prev) {
                    tv = __riscv_vle32_v_f32m1(row_prev + c - 1, vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, tv, vl);
                    tv = __riscv_vle32_v_f32m1(row_prev + c, vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, tv, vl);
                    tv = __riscv_vle32_v_f32m1(row_prev + c + 1, vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, tv, vl);
                }

                if (row_next) {
                    tv = __riscv_vle32_v_f32m1(row_next + c - 1, vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, tv, vl);
                    tv = __riscv_vle32_v_f32m1(row_next + c, vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, tv, vl);
                    tv = __riscv_vle32_v_f32m1(row_next + c + 1, vl);
                    sumv = __riscv_vfadd_vv_f32m1(sumv, tv, vl);
                }

                tv = __riscv_vle32_v_f32m1(row_pair + c, vl);
                sumv = __riscv_vfadd_vv_f32m1(sumv, tv, vl);

                sumv = __riscv_vfmul_vf_f32m1(sumv, inv_count, vl);
                __riscv_vse32_v_f32m1(drow + c, sumv, vl);
                c += (int)vl;
            }
        }

        {
            int c = cols - 1;
            float sum = 0.0f;
            int count = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += src[rr * stride + cc];
                            count += 1;
                        }
                        cc += 1;
                    }
                }
                rr += 1;
            }
            sum += src[paired_row * stride + c];
            count += 1;
            drow[c] = sum / (float)count;
        }
    }
}
