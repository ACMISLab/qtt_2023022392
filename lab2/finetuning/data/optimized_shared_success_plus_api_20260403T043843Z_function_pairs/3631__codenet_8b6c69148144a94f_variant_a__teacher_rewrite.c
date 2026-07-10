/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3631
 * Dataset record id: teacher::codenet_8b6c69148144a94f_variant_a::grounded_direct_v1
 * sample_id: codenet_8b6c69148144a94f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_strided_quad_sums(const int *values, int length, int stride, int target, int *pair_buffer, int pair_capacity, int *lane_hits, int lane_count)
{
    if (values == 0 || pair_buffer == 0 || lane_hits == 0 || length <= 1 || stride <= 0 || pair_capacity <= 0 || lane_count <= 0) {
        return 0;
    }

    for (int i = 0; i < lane_count; ++i) {
        lane_hits[i] = 0;
    }

    int pair_count = 0;
    for (int i = 0; i < length; i += stride) {
        int vi = *(values + i);
        for (int j = i + stride; j < length; j += stride) {
            int slot = pair_count < pair_capacity ? pair_count : (pair_count % pair_capacity);
            *(pair_buffer + slot) = vi + *(values + j);
            ++pair_count;
        }
    }

    int usable_pairs = pair_count < pair_capacity ? pair_count : pair_capacity;
    int hits = 0;

    for (int p = 0; p < usable_pairs; ++p) {
        int left = *(pair_buffer + p);
        for (int q = p; q < usable_pairs; ++q) {
            int sum4 = left + *(pair_buffer + q);
            int lane = (p + 3 * q) % lane_count;
            if (sum4 == target) {
                ++hits;
                *(lane_hits + lane) += 1;
            } else if (sum4 < target) {
                *(lane_hits + lane) += (target - sum4) & 1;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quad_sums(const int *values, int length, int stride, int target, int *pair_buffer, int pair_capacity, int *lane_hits, int lane_count)
{
    if (values == 0 || pair_buffer == 0 || lane_hits == 0 || length <= 1 || stride <= 0 || pair_capacity <= 0 || lane_count <= 0) {
        return 0;
    }

    for (int i = 0; i < lane_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_count - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(lane_hits + i, vz, vl);
        i += (int)vl;
    }

    int pair_count = 0;
    int slot = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < length; i += stride) {
        int vi = *(values + i);
        int j = i + stride;
        if (j >= length) {
            continue;
        }

        int remaining = (length - j + stride - 1) / stride;
        while (remaining > 0) {
            size_t max_chunk = (size_t)remaining;
            if (max_chunk > (size_t)pair_capacity) {
                max_chunk = (size_t)pair_capacity;
            }

            size_t vl = __riscv_vsetvl_e32m1(max_chunk);
            vint32m1_t vj = __riscv_vlse32_v_i32m1(values + j, byte_stride, vl);
            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vj, vi, vl);

            int slot_end = slot + (int)vl;
            if (slot_end <= pair_capacity) {
                __riscv_vse32_v_i32m1(pair_buffer + slot, vsum, vl);
                slot = slot_end;
                if (slot == pair_capacity) {
                    slot = 0;
                }
            } else {
                int first = pair_capacity - slot;
                size_t vl1 = __riscv_vsetvl_e32m1((size_t)first);
                __riscv_vse32_v_i32m1(pair_buffer + slot, vsum, vl1);

                size_t tail = vl - (size_t)first;
                size_t vl2 = __riscv_vsetvl_e32m1(tail);
                vint32m1_t vsum_tail = __riscv_vslidedown_vx_i32m1(vsum, (size_t)first, vl2);
                __riscv_vse32_v_i32m1(pair_buffer, vsum_tail, vl2);
                slot = (int)vl2;
            }

            pair_count += (int)vl;

            int step = (int)vl;
            j += step * stride;
            remaining -= step;
        }
    }

    int usable_pairs = pair_count < pair_capacity ? pair_count : pair_capacity;
    int hits = 0;

    for (int p = 0; p < usable_pairs; ++p) {
        int left = *(pair_buffer + p);
        for (int q = p; q < usable_pairs; ++q) {
            int sum4 = left + *(pair_buffer + q);
            int lane = (p + 3 * q) % lane_count;
            if (sum4 == target) {
                ++hits;
                *(lane_hits + lane) += 1;
            } else if (sum4 < target) {
                *(lane_hits + lane) += (target - sum4) & 1;
            }
        }
    }

    return hits;
}
