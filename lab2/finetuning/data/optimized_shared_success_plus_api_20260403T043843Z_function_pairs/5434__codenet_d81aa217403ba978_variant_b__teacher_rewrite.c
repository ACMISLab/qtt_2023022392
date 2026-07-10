/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5434
 * Dataset record id: teacher::codenet_d81aa217403ba978_variant_b::grounded_direct_v1
 * sample_id: codenet_d81aa217403ba978_variant_b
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
int blend_neighborhood_at_position(const float *src, float *dst, int rows, int cols, int pos)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || pos < 0) {
        return -1;
    }

    int size = rows * cols;
    int index = 0;
    int flag = 0;

    if (size + 2 <= pos) {
        while (index < size) {
            *(dst + index) = *(src + index);
            index++;
        }
        return -2;
    }

    while (index < size && index < pos) {
        *(dst + index) = *(src + index);
        flag++;
        index++;
    }

    if (flag == pos && index < size) {
        int center_r = index / cols;
        int center_c = index % cols;
        int rr = center_r - 1;
        float sum = 0.0f;
        int count = 0;

        while (rr <= center_r + 1) {
            int cc = center_c - 1;
            while (cc <= center_c + 1) {
                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    sum += *(src + rr * cols + cc);
                    count++;
                }
                cc++;
            }
            rr++;
        }

        *(dst + index) = (count > 0) ? (sum / (float)count) : *(src + index);
        index++;
    }

    while (index < size) {
        *(dst + index) = *(src + index);
        index++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blend_neighborhood_at_position(const float *src, float *dst, int rows, int cols, int pos)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || pos < 0) {
        return -1;
    }

    int size = rows * cols;
    int index = 0;

    if ((long long)size + 2 <= (long long)pos) {
        while (index < size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(size - index));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + index, vl);
            __riscv_vse32_v_f32m1(dst + index, v, vl);
            index += (int)vl;
        }
        return -2;
    }

    int prefix_end = (pos < size) ? pos : size;
    while (index < prefix_end) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(prefix_end - index));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(src + index, vl);
        __riscv_vse32_v_f32m1(dst + index, v, vl);
        index += (int)vl;
    }

    if (prefix_end == pos && index < size) {
        int center_r = index / cols;
        int center_c = index % cols;
        int rr = center_r - 1;
        float sum = 0.0f;
        int count = 0;

        while (rr <= center_r + 1) {
            int cc = center_c - 1;
            while (cc <= center_c + 1) {
                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    sum += *(src + rr * cols + cc);
                    count++;
                }
                cc++;
            }
            rr++;
        }

        *(dst + index) = (count > 0) ? (sum / (float)count) : *(src + index);
        index++;
    }

    while (index < size) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - index));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(src + index, vl);
        __riscv_vse32_v_f32m1(dst + index, v, vl);
        index += (int)vl;
    }

    return 0;
}
