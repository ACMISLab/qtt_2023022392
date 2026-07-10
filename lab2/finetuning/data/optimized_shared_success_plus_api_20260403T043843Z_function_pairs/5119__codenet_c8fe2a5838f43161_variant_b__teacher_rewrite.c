/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5119
 * Dataset record id: teacher::codenet_c8fe2a5838f43161_variant_b::grounded_direct_v1
 * sample_id: codenet_c8fe2a5838f43161_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
int locate_key_and_accumulate_block(const int *matrix, int rows, int cols, int key, int block_radius, int *out_sum)
{
    if (matrix == 0 || out_sum == 0 || rows <= 0 || cols <= 0 || block_radius < 0) {
        return -2;
    }

    int total = rows * cols;
    int cursor = 0;
    int previous = -1;
    int last = total - 1;

    while (previous != last) {
        if (matrix[cursor] == key) {
            break;
        }
        previous = cursor;
        cursor++;
    }

    if (previous == last) {
        *out_sum = 0;
        return -1;
    }

    int center_r = cursor / cols;
    int center_c = cursor % cols;

    int r0 = center_r - block_radius;
    int r1 = center_r + block_radius;
    int c0 = center_c - block_radius;
    int c1 = center_c + block_radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    int sum = 0;
    int rr = r0;
    while (rr <= r1) {
        int cc = c0;
        int row_base = rr * cols;
        while (cc <= c1) {
            int dr = rr - center_r;
            if (dr < 0) dr = -dr;
            int dc = cc - center_c;
            if (dc < 0) dc = -dc;
            int weight = block_radius + 1 - (dr > dc ? dr : dc);
            if (weight > 0) {
                sum += matrix[row_base + cc] * weight;
            }
            cc++;
        }
        rr++;
    }

    if (previous >= 0) {
        sum += matrix[previous];
    }

    *out_sum = sum;
    return cursor;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_key_and_accumulate_block(const int *matrix, int rows, int cols, int key, int block_radius, int *out_sum)
{
    if (matrix == 0 || out_sum == 0 || rows <= 0 || cols <= 0 || block_radius < 0) {
        return -2;
    }

    int total = rows * cols;
    int cursor = -1;

    int pos = 0;
    while (pos < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - pos));
        vint32m1_t v = __riscv_vle32_v_i32m1(matrix + pos, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, key, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            cursor = pos + (int)first;
            break;
        }
        pos += (int)vl;
    }

    if (cursor < 0) {
        *out_sum = 0;
        return -1;
    }

    int previous = (cursor > 0) ? (cursor - 1) : -1;
    int center_r = cursor / cols;
    int center_c = cursor - center_r * cols;

    int r0 = center_r - block_radius;
    int r1 = center_r + block_radius;
    int c0 = center_c - block_radius;
    int c1 = center_c + block_radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    int sum_scalar = 0;

    for (int rr = r0; rr <= r1; ++rr) {
        int row_base = rr * cols;
        int dr = rr - center_r;
        if (dr < 0) dr = -dr;

        int mid_l = center_c - dr;
        int mid_r = center_c + dr;
        if (mid_l < c0) mid_l = c0;
        if (mid_r > c1) mid_r = c1;

        for (int cc = c0; cc < mid_l; ++cc) {
            int dc = center_c - cc;
            int weight = (block_radius + 1) - dc;
            sum_scalar += matrix[row_base + cc] * weight;
        }

        if (mid_l <= mid_r) {
            int w_mid = (block_radius + 1) - dr;
            const int *ptr = matrix + row_base + mid_l;
            int remaining = mid_r - mid_l + 1;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vle32_v_i32m1(ptr, vl);
                vint32m1_t vw = __riscv_vmul_vx_i32m1(v, w_mid, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vw, vl);
                ptr += vl;
                remaining -= (int)vl;
            }
        }

        for (int cc = mid_r + 1; cc <= c1; ++cc) {
            int dc = cc - center_c;
            int weight = (block_radius + 1) - dc;
            sum_scalar += matrix[row_base + cc] * weight;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int sum_vec = 0;
    __riscv_vse32_v_i32m1(&sum_vec, red, 1);

    int sum = sum_scalar + sum_vec;
    if (previous >= 0) {
        sum += matrix[previous];
    }

    *out_sum = sum;
    return cursor;
}
