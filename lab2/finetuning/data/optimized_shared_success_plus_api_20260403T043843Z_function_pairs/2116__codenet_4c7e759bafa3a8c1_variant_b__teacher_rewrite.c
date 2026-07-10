/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2116
 * Dataset record id: teacher::codenet_4c7e759bafa3a8c1_variant_b::grounded_direct_v1
 * sample_id: codenet_4c7e759bafa3a8c1_variant_b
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
int partition_matrix_rows_by_window_mean(float *matrix, int rows, int cols, int top, int bottom, int left, int right)
{
    int i, j, k, width;
    float pivot;

    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (top < 0) {
        top = 0;
    }
    if (bottom >= rows) {
        bottom = rows - 1;
    }
    if (left < 0) {
        left = 0;
    }
    if (right >= cols) {
        right = cols - 1;
    }
    if (top >= bottom || left > right) {
        return top;
    }

    width = right - left + 1;
    i = top;
    j = bottom;

    {
        float top_sum = 0.0f;
        float bottom_sum = 0.0f;
        k = left;
        while (k <= right) {
            top_sum += matrix[top * cols + k];
            bottom_sum += matrix[bottom * cols + k];
            k++;
        }
        pivot = (top_sum + bottom_sum) / (2.0f * (float)width);
    }

    while (1) {
        while (i <= bottom) {
            float row_sum = 0.0f;
            k = left;
            while (k <= right) {
                row_sum += matrix[i * cols + k];
                k++;
            }
            if (row_sum / (float)width >= pivot) {
                break;
            }
            i++;
        }

        while (j >= top) {
            float row_sum = 0.0f;
            k = left;
            while (k <= right) {
                row_sum += matrix[j * cols + k];
                k++;
            }
            if (row_sum / (float)width <= pivot) {
                break;
            }
            j--;
        }

        if (i >= j || i > bottom || j < top) {
            return (j < top) ? top : j;
        }

        k = 0;
        while (k < cols) {
            float tmp = matrix[i * cols + k];
            matrix[i * cols + k] = matrix[j * cols + k];
            matrix[j * cols + k] = tmp;
            k++;
        }

        i++;
        j--;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_matrix_rows_by_window_mean(float *matrix, int rows, int cols, int top, int bottom, int left, int right)
{
    int i, j, k, width;
    float pivot;

    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (top < 0) {
        top = 0;
    }
    if (bottom >= rows) {
        bottom = rows - 1;
    }
    if (left < 0) {
        left = 0;
    }
    if (right >= cols) {
        right = cols - 1;
    }
    if (top >= bottom || left > right) {
        return top;
    }

    width = right - left + 1;
    i = top;
    j = bottom;

    {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)width);
        vfloat32m1_t vsum_top = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vsum_bottom = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

        const float *pt_base = matrix + top * cols + left;
        const float *pb_base = matrix + bottom * cols + left;
        int off = 0;
        while (off < width) {
            int rem = width - off;
            vbool32_t m =
                __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vl);
            vfloat32m1_t vt = __riscv_vle32_v_f32m1_m(m, pt_base + off, vl);
            vfloat32m1_t vb = __riscv_vle32_v_f32m1_m(m, pb_base + off, vl);
            vsum_top = __riscv_vfadd_vv_f32m1_m(m, vsum_top, vt, vl);
            vsum_bottom = __riscv_vfadd_vv_f32m1_m(m, vsum_bottom, vb, vl);
            off += (int)vl;
        }

        vfloat32m1_t rt = __riscv_vfredusum_vs_f32m1_f32m1(vsum_top, vzero, vl);
        vfloat32m1_t rb =
            __riscv_vfredusum_vs_f32m1_f32m1(vsum_bottom, vzero, vl);
        float top_sum = 0.0f;
        float bottom_sum = 0.0f;
        __riscv_vse32_v_f32m1(&top_sum, rt, 1);
        __riscv_vse32_v_f32m1(&bottom_sum, rb, 1);
        pivot = (top_sum + bottom_sum) / (2.0f * (float)width);
    }

    while (1) {
        while (i <= bottom) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)width);
            vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            const float *pr_base = matrix + i * cols + left;
            int off = 0;
            while (off < width) {
                int rem = width - off;
                vbool32_t m =
                    __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vl);
                vfloat32m1_t vr = __riscv_vle32_v_f32m1_m(m, pr_base + off, vl);
                vsum = __riscv_vfadd_vv_f32m1_m(m, vsum, vr, vl);
                off += (int)vl;
            }

            vfloat32m1_t rr = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vl);
            float row_sum = 0.0f;
            __riscv_vse32_v_f32m1(&row_sum, rr, 1);

            if (row_sum / (float)width >= pivot) {
                break;
            }
            i++;
        }

        while (j >= top) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)width);
            vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            const float *pr_base = matrix + j * cols + left;
            int off = 0;
            while (off < width) {
                int rem = width - off;
                vbool32_t m =
                    __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vl);
                vfloat32m1_t vr = __riscv_vle32_v_f32m1_m(m, pr_base + off, vl);
                vsum = __riscv_vfadd_vv_f32m1_m(m, vsum, vr, vl);
                off += (int)vl;
            }

            vfloat32m1_t rr = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vl);
            float row_sum = 0.0f;
            __riscv_vse32_v_f32m1(&row_sum, rr, 1);

            if (row_sum / (float)width <= pivot) {
                break;
            }
            j--;
        }

        if (i >= j || i > bottom || j < top) {
            return (j < top) ? top : j;
        }

        k = 0;
        while (k < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - k));
            float *pi = matrix + i * cols + k;
            float *pj = matrix + j * cols + k;
            vfloat32m1_t vi = __riscv_vle32_v_f32m1(pi, vl);
            vfloat32m1_t vj = __riscv_vle32_v_f32m1(pj, vl);
            __riscv_vse32_v_f32m1(pi, vj, vl);
            __riscv_vse32_v_f32m1(pj, vi, vl);
            k += (int)vl;
        }

        i++;
        j--;
    }
}
