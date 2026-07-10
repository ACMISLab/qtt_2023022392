/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6904
 * Dataset record id: teacher::codenet_7e821e35154fd37b_variant_b::grounded_direct_v1
 * sample_id: codenet_7e821e35154fd37b_variant_b
 * split: val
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
void reorder_smooth_rows_by_curvature(const float *matrix, int rows, int cols, int stride,
                                      int *row_order, float *scores, float *out, int out_stride)
{
    int r = 0;
    while (r < rows) {
        float s = 0.0f;
        int c = 1;
        while (c + 1 < cols) {
            float left = matrix[r * stride + c - 1];
            float mid = matrix[r * stride + c];
            float right = matrix[r * stride + c + 1];
            float d = left - 2.0f * mid + right;
            if (d < 0.0f) {
                d = -d;
            }
            s += d;
            c++;
        }
        scores[r] = s;
        row_order[r] = r;
        r++;
    }

    r = 1;
    while (r < rows) {
        int key_row = row_order[r];
        float key_score = scores[key_row];
        int j = r - 1;
        while (j >= 0 && scores[row_order[j]] > key_score) {
            row_order[j + 1] = row_order[j];
            j--;
        }
        row_order[j + 1] = key_row;
        r++;
    }

    r = 0;
    while (r < rows) {
        int src_r = row_order[r];
        int c = 0;
        while (c < cols) {
            float acc = matrix[src_r * stride + c];
            int n = 1;
            if (src_r > 0) {
                acc += matrix[(src_r - 1) * stride + c];
                n++;
            }
            if (src_r + 1 < rows) {
                acc += matrix[(src_r + 1) * stride + c];
                n++;
            }
            out[r * out_stride + c] = acc / (float)n;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_smooth_rows_by_curvature(const float *matrix, int rows, int cols, int stride, int *row_order, float *scores, float *out, int out_stride)
{
    int r = 0;
    while (r < rows) {
        float s = 0.0f;
        int c = 1;
        while (c + 1 < cols) {
            float left = matrix[r * stride + c - 1];
            float mid = matrix[r * stride + c];
            float right = matrix[r * stride + c + 1];
            float d = left - 2.0f * mid + right;
            if (d < 0.0f) {
                d = -d;
            }
            s += d;
            c++;
        }
        scores[r] = s;
        row_order[r] = r;
        r++;
    }

    r = 1;
    while (r < rows) {
        int key_row = row_order[r];
        float key_score = scores[key_row];
        int j = r - 1;
        while (j >= 0 && scores[row_order[j]] > key_score) {
            row_order[j + 1] = row_order[j];
            j--;
        }
        row_order[j + 1] = key_row;
        r++;
    }

    r = 0;
    while (r < rows) {
        int src_r = row_order[r];
        const float *src0 = matrix + src_r * stride;
        const float *srcm1 = (src_r > 0) ? (matrix + (src_r - 1) * stride) : (const float *)0;
        const float *srcp1 = (src_r + 1 < rows) ? (matrix + (src_r + 1) * stride) : (const float *)0;
        float *dst = out + r * out_stride;

        int c = 0;
        if (srcm1 && srcp1) {
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
                vfloat32m4_t v0 = __riscv_vle32_v_f32m4(src0 + c, vl);
                vfloat32m4_t vm1 = __riscv_vle32_v_f32m4(srcm1 + c, vl);
                vfloat32m4_t vp1 = __riscv_vle32_v_f32m4(srcp1 + c, vl);
                vfloat32m4_t vacc = __riscv_vfadd_vv_f32m4(v0, vm1, vl);
                vacc = __riscv_vfadd_vv_f32m4(vacc, vp1, vl);
                vacc = __riscv_vfmul_vf_f32m4(vacc, 0.3333333333333333f, vl);
                __riscv_vse32_v_f32m4(dst + c, vacc, vl);
                c += (int)vl;
            }
        } else if (srcm1) {
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
                vfloat32m4_t v0 = __riscv_vle32_v_f32m4(src0 + c, vl);
                vfloat32m4_t vm1 = __riscv_vle32_v_f32m4(srcm1 + c, vl);
                vfloat32m4_t vacc = __riscv_vfadd_vv_f32m4(v0, vm1, vl);
                vacc = __riscv_vfmul_vf_f32m4(vacc, 0.5f, vl);
                __riscv_vse32_v_f32m4(dst + c, vacc, vl);
                c += (int)vl;
            }
        } else if (srcp1) {
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
                vfloat32m4_t v0 = __riscv_vle32_v_f32m4(src0 + c, vl);
                vfloat32m4_t vp1 = __riscv_vle32_v_f32m4(srcp1 + c, vl);
                vfloat32m4_t vacc = __riscv_vfadd_vv_f32m4(v0, vp1, vl);
                vacc = __riscv_vfmul_vf_f32m4(vacc, 0.5f, vl);
                __riscv_vse32_v_f32m4(dst + c, vacc, vl);
                c += (int)vl;
            }
        } else {
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
                vfloat32m4_t v0 = __riscv_vle32_v_f32m4(src0 + c, vl);
                __riscv_vse32_v_f32m4(dst + c, v0, vl);
                c += (int)vl;
            }
        }

        r++;
    }
}
