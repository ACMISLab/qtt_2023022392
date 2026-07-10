/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0575
 * Dataset record id: teacher::codenet_105fb028ac453c06_variant_a::whitelist_strict_v1
 * sample_id: codenet_105fb028ac453c06_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int insert_with_stride_reduction(int *buffer, int size, int capacity, int pos_hint, int value, int stride, long long *stride_sum) {
    if (buffer == 0 || stride_sum == 0 || capacity <= 0 || size < 0 || size > capacity || stride <= 0) {
        return -1;
    }

    int active = size;
    if (active == capacity) {
        active = capacity - 1;
    }

    if (pos_hint < 0) {
        pos_hint = 0;
    } else if (pos_hint > active) {
        pos_hint = active;
    }

    int index = 0;
    if (active + 2 > pos_hint) {
        while (index < pos_hint && buffer[index] <= value) {
            index++;
        }
    } else {
        index = active;
    }

    int move = active;
    while (move > index) {
        buffer[move] = buffer[move - 1];
        move--;
    }
    buffer[index] = value;

    int new_size = active + 1;
    long long sum = 0;
    int i = 0;
    while (i < new_size) {
        int *cell = buffer + i;
        if ((*cell & 1) != 0) {
            *cell += i;
        }
        sum += (long long)(*cell);
        i += stride;
    }

    *stride_sum = sum;
    return new_size;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int insert_with_stride_reduction(int *buffer, int size, int capacity, int pos_hint, int value, int stride, long long *stride_sum)
{
    if (buffer == 0 || stride_sum == 0 || capacity <= 0 || size < 0 || size > capacity || stride <= 0) {
        return -1;
    }

    int active = size;
    if (active == capacity) {
        active = capacity - 1;
    }

    if (pos_hint < 0) {
        pos_hint = 0;
    } else if (pos_hint > active) {
        pos_hint = active;
    }

    int index = 0;
    if (active + 2 > pos_hint) {
        while (index < pos_hint && buffer[index] <= value) {
            index++;
        }
    } else {
        index = active;
    }

    int move = active;
    while (move > index) {
        buffer[move] = buffer[move - 1];
        move--;
    }
    buffer[index] = value;

    int new_size = active + 1;
    long long sum = 0;
    int i = 0;
    long byte_stride = (long)stride * (long)sizeof(int);

    while (i < new_size) {
        int remaining = ((new_size - 1 - i) / stride) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t v = __riscv_vlse32_v_i32m1(buffer + i, byte_stride, vl);
        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx_u = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid_u, (unsigned)stride, vl), (unsigned)i, vl);
        vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(idx_u);
        vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(v, 1, vl), 0, vl);
        vint32m1_t v_updated = __riscv_vadd_vv_i32m1_m(odd, v, idx, vl);
        __riscv_vsse32_v_i32m1(buffer + i, byte_stride, v_updated, vl);

        vint64m1_t zero64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red64 = __riscv_vwredsum_vs_i32m1_i64m1(v_updated, zero64, vl);
        sum += (long long)__riscv_vmv_x_s_i64m1_i64(red64);

        i += (int)(vl * (size_t)stride);
    }

    *stride_sum = sum;
    return new_size;
}
