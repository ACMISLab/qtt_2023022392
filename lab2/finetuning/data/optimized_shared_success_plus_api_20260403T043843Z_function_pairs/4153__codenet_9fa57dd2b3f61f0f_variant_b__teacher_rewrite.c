/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4153
 * Dataset record id: teacher::codenet_9fa57dd2b3f61f0f_variant_b::grounded_direct_v1
 * sample_id: codenet_9fa57dd2b3f61f0f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
float selected_plane_box_average(const int *cuts, int cut_count, int key,
                                 const float *planes, int plane_count,
                                 int rows, int cols,
                                 int center_r, int center_c, int radius)
{
    if (!planes || plane_count <= 0 || rows <= 0 || cols <= 0 || radius < 0 || (cut_count > 0 && !cuts)) {
        return 0.0f;
    }

    int selected = 0;
    for (selected = 0; selected < cut_count; ++selected) {
        if (cuts[selected] > key) {
            break;
        }
    }
    if (selected >= plane_count) {
        selected = plane_count - 1;
    }

    int r0 = center_r - radius;
    int r1 = center_r + radius;
    int c0 = center_c - radius;
    int c1 = center_c + radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    int plane_offset = selected * rows * cols;
    float sum = 0.0f;
    int count = 0;

    for (int r = r0; r <= r1; ++r) {
        int base = plane_offset + r * cols;
        for (int c = c0; c <= c1; ++c) {
            sum += planes[base + c];
            ++count;
        }
    }

    return count > 0 ? sum / (float)count : 0.0f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float selected_plane_box_average(const int *cuts, int cut_count, int key, const float *planes, int plane_count, int rows, int cols, int center_r, int center_c, int radius)
{
    if (!planes || plane_count <= 0 || rows <= 0 || cols <= 0 || radius < 0 || (cut_count > 0 && !cuts)) {
        return 0.0f;
    }

    int selected = 0;
    for (selected = 0; selected < cut_count; ++selected) {
        if (cuts[selected] > key) {
            break;
        }
    }
    if (selected >= plane_count) {
        selected = plane_count - 1;
    }

    int r0 = center_r - radius;
    int r1 = center_r + radius;
    int c0 = center_c - radius;
    int c1 = center_c + radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    if (r0 > r1 || c0 > c1) {
        return 0.0f;
    }

    int plane_offset = selected * rows * cols;
    int width = c1 - c0 + 1;
    int height = r1 - r0 + 1;
    int count = width * height;
    if (count <= 0) {
        return 0.0f;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int r = r0; r <= r1; ++r) {
        const float *row_ptr = planes + plane_offset + r * cols + c0;
        int remaining = width;
        int off = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + off, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, v, vl);
            off += (int)vl;
            remaining -= (int)vl;
        }
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    float sum = __riscv_vfmv_f_s_f32m1_f32(vred);
    return sum / (float)count;
}
