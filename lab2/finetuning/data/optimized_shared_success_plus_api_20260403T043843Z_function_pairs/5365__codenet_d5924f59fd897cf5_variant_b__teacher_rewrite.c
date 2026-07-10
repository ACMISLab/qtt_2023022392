/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5365
 * Dataset record id: teacher::codenet_d5924f59fd897cf5_variant_b::grounded_direct_v1
 * sample_id: codenet_d5924f59fd897cf5_variant_b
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
int reorder_rows_by_cross_neighborhood(float *matrix, int rows, int cols, int stride, float *row_score)
{
    int i, j;
    int start, end;
    int changed;
    int swap_count = 0;

    if (matrix == 0 || row_score == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (i = 0; i < rows; ++i) {
        float acc = 0.0f;
        for (j = 0; j < cols; ++j) {
            float c = matrix[i * stride + j];
            float d;

            if (j > 0) {
                d = c - matrix[i * stride + (j - 1)];
                if (d < 0.0f) d = -d;
                acc += d;
            }
            if (j + 1 < cols) {
                d = c - matrix[i * stride + (j + 1)];
                if (d < 0.0f) d = -d;
                acc += d;
            }
            if (i > 0) {
                d = c - matrix[(i - 1) * stride + j];
                if (d < 0.0f) d = -d;
                acc += d;
            }
            if (i + 1 < rows) {
                d = c - matrix[(i + 1) * stride + j];
                if (d < 0.0f) d = -d;
                acc += d;
            }
        }
        row_score[i] = acc;
    }

    start = 0;
    end = rows - 1;

    while (start < end) {
        changed = 0;
        for (i = start; i < end; ++i) {
            if (row_score[i] > row_score[i + 1]) {
                float s = row_score[i];
                row_score[i] = row_score[i + 1];
                row_score[i + 1] = s;

                for (j = 0; j < cols; ++j) {
                    float t = matrix[i * stride + j];
                    matrix[i * stride + j] = matrix[(i + 1) * stride + j];
                    matrix[(i + 1) * stride + j] = t;
                }

                changed = 1;
                ++swap_count;
            }
        }

        if (!changed) {
            break;
        }
        --end;

        changed = 0;
        for (i = end - 1; i >= start; --i) {
            if (row_score[i] > row_score[i + 1]) {
                float s = row_score[i];
                row_score[i] = row_score[i + 1];
                row_score[i + 1] = s;

                for (j = 0; j < cols; ++j) {
                    float t = matrix[i * stride + j];
                    matrix[i * stride + j] = matrix[(i + 1) * stride + j];
                    matrix[(i + 1) * stride + j] = t;
                }

                changed = 1;
                ++swap_count;
            }
        }
        ++start;

        if (!changed) {
            break;
        }
    }

    return swap_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reorder_rows_by_cross_neighborhood(float *matrix, int rows, int cols, int stride, float *row_score)
{
    int swap_count = 0;

    if (matrix == 0 || row_score == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        const float *row = matrix + (ptrdiff_t)i * (ptrdiff_t)stride;
        const float *row_up = (i > 0) ? (matrix + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride) : (const float *)0;
        const float *row_down = (i + 1 < rows) ? (matrix + (ptrdiff_t)(i + 1) * (ptrdiff_t)stride) : (const float *)0;

        size_t vlacc = __riscv_vsetvl_e32m1((size_t)cols);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlacc);

        if (row_up != 0) {
            for (int j = 0; j < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                vfloat32m1_t vc = __riscv_vle32_v_f32m1(row + j, vl);
                vfloat32m1_t vu = __riscv_vle32_v_f32m1(row_up + j, vl);
                vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vc, vu, vl);
                vdiff = __riscv_vfabs_v_f32m1(vdiff, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, vdiff, vl);
                j += (int)vl;
            }
        }

        if (row_down != 0) {
            for (int j = 0; j < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                vfloat32m1_t vc = __riscv_vle32_v_f32m1(row + j, vl);
                vfloat32m1_t vd = __riscv_vle32_v_f32m1(row_down + j, vl);
                vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vc, vd, vl);
                vdiff = __riscv_vfabs_v_f32m1(vdiff, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, vdiff, vl);
                j += (int)vl;
            }
        }

        if (cols > 1) {
            int limit = cols - 1;
            for (int j = 0; j < limit; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - j));
                vfloat32m1_t v0 = __riscv_vle32_v_f32m1(row + j, vl);
                vfloat32m1_t v1 = __riscv_vle32_v_f32m1(row + j + 1, vl);
                vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(v0, v1, vl);
                vdiff = __riscv_vfabs_v_f32m1(vdiff, vl);
                vdiff = __riscv_vfmul_vf_f32m1(vdiff, 2.0f, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, vdiff, vl);
                j += (int)vl;
            }
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlacc);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlacc);
        float acc = 0.0f;
        __riscv_vse32_v_f32m1(&acc, vred, 1);
        row_score[i] = acc;
    }

    int start = 0;
    int end = rows - 1;

    while (start < end) {
        int changed = 0;

        for (int i = start; i < end; ++i) {
            if (row_score[i] > row_score[i + 1]) {
                float s = row_score[i];
                row_score[i] = row_score[i + 1];
                row_score[i + 1] = s;

                float *r0 = matrix + (ptrdiff_t)i * (ptrdiff_t)stride;
                float *r1 = matrix + (ptrdiff_t)(i + 1) * (ptrdiff_t)stride;
                for (int j = 0; j < cols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                    vfloat32m1_t a = __riscv_vle32_v_f32m1(r0 + j, vl);
                    vfloat32m1_t b = __riscv_vle32_v_f32m1(r1 + j, vl);
                    __riscv_vse32_v_f32m1(r0 + j, b, vl);
                    __riscv_vse32_v_f32m1(r1 + j, a, vl);
                    j += (int)vl;
                }

                changed = 1;
                ++swap_count;
            }
        }

        if (!changed) {
            break;
        }
        --end;

        changed = 0;
        for (int i = end - 1; i >= start; --i) {
            if (row_score[i] > row_score[i + 1]) {
                float s = row_score[i];
                row_score[i] = row_score[i + 1];
                row_score[i + 1] = s;

                float *r0 = matrix + (ptrdiff_t)i * (ptrdiff_t)stride;
                float *r1 = matrix + (ptrdiff_t)(i + 1) * (ptrdiff_t)stride;
                for (int j = 0; j < cols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                    vfloat32m1_t a = __riscv_vle32_v_f32m1(r0 + j, vl);
                    vfloat32m1_t b = __riscv_vle32_v_f32m1(r1 + j, vl);
                    __riscv_vse32_v_f32m1(r0 + j, b, vl);
                    __riscv_vse32_v_f32m1(r1 + j, a, vl);
                    j += (int)vl;
                }

                changed = 1;
                ++swap_count;
            }
        }
        ++start;

        if (!changed) {
            break;
        }
    }

    return swap_count;
}
