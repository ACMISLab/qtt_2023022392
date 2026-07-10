/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5420
 * Dataset record id: teacher::codenet_d7cdf4164bb7f7e8_variant_b::grounded_direct_v1
 * sample_id: codenet_d7cdf4164bb7f7e8_variant_b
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
void block_pair_neighborhood_accumulate(const float *src, float *dst, int rows, int cols, int block_rows, int block_cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int r_limit = br + block_rows;
        if (r_limit > rows) {
            r_limit = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_limit = bc + block_cols;
            if (c_limit > cols) {
                c_limit = cols;
            }

            int top = br;
            int bottom = r_limit - 1;
            while (top <= bottom) {
                int left = bc;
                int right = c_limit - 1;

                while (left <= right) {
                    int a_idx = top * cols + left;
                    int b_idx = bottom * cols + right;

                    float a_sum = 0.0f;
                    int rr = top - 1;
                    while (rr <= top + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = left - 1;
                            while (cc <= left + 1) {
                                if (cc >= 0 && cc < cols) {
                                    a_sum += src[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    float b_sum = 0.0f;
                    rr = bottom - 1;
                    while (rr <= bottom + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = right - 1;
                            while (cc <= right + 1) {
                                if (cc >= 0 && cc < cols) {
                                    b_sum += src[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    dst[a_idx] = 0.75f * a_sum + 0.25f * (src[a_idx] - src[b_idx]);
                    dst[b_idx] = 0.75f * b_sum + 0.25f * (src[b_idx] - src[a_idx]);

                    left++;
                    right--;
                }

                top++;
                bottom--;
            }

            bc = c_limit;
        }

        br = r_limit;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_pair_neighborhood_accumulate(const float *src, float *dst, int rows, int cols, int block_rows, int block_cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int r_limit = br + block_rows;
        if (r_limit > rows) {
            r_limit = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_limit = bc + block_cols;
            if (c_limit > cols) {
                c_limit = cols;
            }

            int top = br;
            int bottom = r_limit - 1;
            while (top <= bottom) {
                int width = c_limit - bc;
                int half = width / 2;

                int k = 0;
                while (k < half) {
                    int left_col = bc + k;

                    if (top > 0 && top < rows - 1 && left_col > 0 && left_col < cols - 1) {
                        size_t avl = (size_t)(half - k);
                        int max_cols = cols - 1 - left_col;
                        if ((size_t)max_cols < avl) {
                            avl = (size_t)max_cols;
                        }

                        size_t vl = __riscv_vsetvl_e32m1(avl);
                        const float *b_base = src + bottom * cols + (c_limit - 1 - k);
                        vfloat32m1_t vb = __riscv_vlse32_v_f32m1(b_base, -(long)sizeof(float), vl);

                        const float *r0 = src + (top - 1) * cols + (left_col - 1);
                        const float *r1 = src + top * cols + (left_col - 1);
                        const float *r2 = src + (top + 1) * cols + (left_col - 1);

                        vfloat32m1_t v00 = __riscv_vle32_v_f32m1(r0, vl);
                        vfloat32m1_t v01 = __riscv_vle32_v_f32m1(r0 + 1, vl);
                        vfloat32m1_t v02 = __riscv_vle32_v_f32m1(r0 + 2, vl);
                        vfloat32m1_t v10 = __riscv_vle32_v_f32m1(r1, vl);
                        vfloat32m1_t v11 = __riscv_vle32_v_f32m1(r1 + 1, vl);
                        vfloat32m1_t v12 = __riscv_vle32_v_f32m1(r1 + 2, vl);
                        vfloat32m1_t v20 = __riscv_vle32_v_f32m1(r2, vl);
                        vfloat32m1_t v21 = __riscv_vle32_v_f32m1(r2 + 1, vl);
                        vfloat32m1_t v22 = __riscv_vle32_v_f32m1(r2 + 2, vl);

                        vfloat32m1_t a_sum = __riscv_vfadd_vv_f32m1(v00, v01, vl);
                        a_sum = __riscv_vfadd_vv_f32m1(a_sum, v02, vl);
                        a_sum = __riscv_vfadd_vv_f32m1(a_sum, v10, vl);
                        a_sum = __riscv_vfadd_vv_f32m1(a_sum, v11, vl);
                        a_sum = __riscv_vfadd_vv_f32m1(a_sum, v12, vl);
                        a_sum = __riscv_vfadd_vv_f32m1(a_sum, v20, vl);
                        a_sum = __riscv_vfadd_vv_f32m1(a_sum, v21, vl);
                        a_sum = __riscv_vfadd_vv_f32m1(a_sum, v22, vl);

                        vfloat32m1_t diff = __riscv_vfmacc_vf_f32m1(v11, -1.0f, vb, vl);

                        vfloat32m1_t out = __riscv_vfmul_vf_f32m1(a_sum, 0.75f, vl);
                        diff = __riscv_vfmul_vf_f32m1(diff, 0.25f, vl);
                        out = __riscv_vfadd_vv_f32m1(out, diff, vl);

                        __riscv_vse32_v_f32m1(dst + top * cols + left_col, out, vl);
                        k += (int)vl;
                    } else {
                        int right_col = c_limit - 1 - k;
                        int a_idx = top * cols + left_col;
                        int b_idx = bottom * cols + right_col;

                        float a_sum = 0.0f;
                        int rr = top - 1;
                        while (rr <= top + 1) {
                            if (rr >= 0 && rr < rows) {
                                int cc = left_col - 1;
                                while (cc <= left_col + 1) {
                                    if (cc >= 0 && cc < cols) {
                                        a_sum += src[rr * cols + cc];
                                    }
                                    cc++;
                                }
                            }
                            rr++;
                        }

                        dst[a_idx] = 0.75f * a_sum + 0.25f * (src[a_idx] - src[b_idx]);
                        k++;
                    }
                }

                int right_start = c_limit - half;
                k = 0;
                while (k < half) {
                    int right_col = right_start + k;

                    if (bottom > 0 && bottom < rows - 1 && right_col > 0 && right_col < cols - 1) {
                        size_t avl = (size_t)(half - k);
                        int max_cols = cols - 1 - right_col;
                        if ((size_t)max_cols < avl) {
                            avl = (size_t)max_cols;
                        }

                        size_t vl = __riscv_vsetvl_e32m1(avl);
                        const float *a_base = src + top * cols + (bc + (half - 1 - k));
                        vfloat32m1_t va = __riscv_vlse32_v_f32m1(a_base, -(long)sizeof(float), vl);

                        const float *r0 = src + (bottom - 1) * cols + (right_col - 1);
                        const float *r1 = src + bottom * cols + (right_col - 1);
                        const float *r2 = src + (bottom + 1) * cols + (right_col - 1);

                        vfloat32m1_t v00 = __riscv_vle32_v_f32m1(r0, vl);
                        vfloat32m1_t v01 = __riscv_vle32_v_f32m1(r0 + 1, vl);
                        vfloat32m1_t v02 = __riscv_vle32_v_f32m1(r0 + 2, vl);
                        vfloat32m1_t v10 = __riscv_vle32_v_f32m1(r1, vl);
                        vfloat32m1_t v11 = __riscv_vle32_v_f32m1(r1 + 1, vl);
                        vfloat32m1_t v12 = __riscv_vle32_v_f32m1(r1 + 2, vl);
                        vfloat32m1_t v20 = __riscv_vle32_v_f32m1(r2, vl);
                        vfloat32m1_t v21 = __riscv_vle32_v_f32m1(r2 + 1, vl);
                        vfloat32m1_t v22 = __riscv_vle32_v_f32m1(r2 + 2, vl);

                        vfloat32m1_t b_sum = __riscv_vfadd_vv_f32m1(v00, v01, vl);
                        b_sum = __riscv_vfadd_vv_f32m1(b_sum, v02, vl);
                        b_sum = __riscv_vfadd_vv_f32m1(b_sum, v10, vl);
                        b_sum = __riscv_vfadd_vv_f32m1(b_sum, v11, vl);
                        b_sum = __riscv_vfadd_vv_f32m1(b_sum, v12, vl);
                        b_sum = __riscv_vfadd_vv_f32m1(b_sum, v20, vl);
                        b_sum = __riscv_vfadd_vv_f32m1(b_sum, v21, vl);
                        b_sum = __riscv_vfadd_vv_f32m1(b_sum, v22, vl);

                        vfloat32m1_t diff = __riscv_vfmacc_vf_f32m1(v11, -1.0f, va, vl);

                        vfloat32m1_t out = __riscv_vfmul_vf_f32m1(b_sum, 0.75f, vl);
                        diff = __riscv_vfmul_vf_f32m1(diff, 0.25f, vl);
                        out = __riscv_vfadd_vv_f32m1(out, diff, vl);

                        __riscv_vse32_v_f32m1(dst + bottom * cols + right_col, out, vl);
                        k += (int)vl;
                    } else {
                        int left_col = bc + (half - 1 - k);
                        int a_idx = top * cols + left_col;
                        int b_idx = bottom * cols + right_col;

                        float b_sum = 0.0f;
                        int rr = bottom - 1;
                        while (rr <= bottom + 1) {
                            if (rr >= 0 && rr < rows) {
                                int cc = right_col - 1;
                                while (cc <= right_col + 1) {
                                    if (cc >= 0 && cc < cols) {
                                        b_sum += src[rr * cols + cc];
                                    }
                                    cc++;
                                }
                            }
                            rr++;
                        }

                        dst[b_idx] = 0.75f * b_sum + 0.25f * (src[b_idx] - src[a_idx]);
                        k++;
                    }
                }

                if ((width & 1) != 0) {
                    int center_col = bc + half;
                    int a_idx = top * cols + center_col;
                    int b_idx = bottom * cols + center_col;

                    float a_sum = 0.0f;
                    int rr = top - 1;
                    while (rr <= top + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = center_col - 1;
                            while (cc <= center_col + 1) {
                                if (cc >= 0 && cc < cols) {
                                    a_sum += src[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    float b_sum = 0.0f;
                    rr = bottom - 1;
                    while (rr <= bottom + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = center_col - 1;
                            while (cc <= center_col + 1) {
                                if (cc >= 0 && cc < cols) {
                                    b_sum += src[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    dst[a_idx] = 0.75f * a_sum + 0.25f * (src[a_idx] - src[b_idx]);
                    dst[b_idx] = 0.75f * b_sum + 0.25f * (src[b_idx] - src[a_idx]);
                }

                top++;
                bottom--;
            }

            bc = c_limit;
        }

        br = r_limit;
    }
}
