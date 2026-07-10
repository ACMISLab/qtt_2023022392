/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6498
 * Dataset record id: teacher::codenet_19b4c49564e66461_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_19b4c49564e66461_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int insert_sorted_strided_keep_smallest(int *items, int count, int capacity, int stride, int item, long long *move_cost)
{
    if (items == 0 || capacity <= 0 || stride <= 0) {
        return 0;
    }
    if (count < 0) {
        count = 0;
    }
    if (count > capacity) {
        count = capacity;
    }

    int pos = 0;
    for (pos = 0; pos < count; ++pos) {
        int current = items[pos * stride];
        if (current >= item) {
            break;
        }
    }

    if (count == capacity && pos == capacity) {
        if (move_cost != 0) {
            *move_cost = 0;
        }
        return count;
    }

    int new_count = (count < capacity) ? (count + 1) : count;
    long long cost = 0;

    for (int j = new_count - 1; j > pos; --j) {
        int src_idx = (j - 1) * stride;
        int dst_idx = j * stride;
        int moved = items[src_idx];
        items[dst_idx] = moved;
        if (moved > item) {
            cost += (long long)(moved - item);
        } else {
            cost += (long long)(item - moved);
        }
    }

    items[pos * stride] = item;
    if (move_cost != 0) {
        *move_cost = cost;
    }
    return new_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int insert_sorted_strided_keep_smallest(int *items, int count, int capacity, int stride, int item, long long *move_cost)
{
    if (items == 0 || capacity <= 0 || stride <= 0) {
        return 0;
    }
    if (count < 0) {
        count = 0;
    }
    if (count > capacity) {
        count = capacity;
    }

    int pos = 0;
    for (pos = 0; pos < count; ++pos) {
        int current = items[pos * stride];
        if (current >= item) {
            break;
        }
    }

    if (count == capacity && pos == capacity) {
        if (move_cost != 0) {
            *move_cost = 0;
        }
        return count;
    }

    int new_count = (count < capacity) ? (count + 1) : count;
    int shift_count = (new_count - 1) - pos;
    long long cost = 0;

    if (shift_count > 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        {
            int remaining = shift_count;
            const int *p = items + pos * stride;

            size_t vlmax32 = __riscv_vsetvl_e32m1((size_t)remaining);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax32);

            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax32);

            while (remaining > 0) {
                if (remaining >= (int)vlmax32) {
                    vint32m1_t vmoved = __riscv_vlse32_v_i32m1(p, byte_stride, vlmax32);
                    vint32m1_t d1 = __riscv_vsub_vx_i32m1(vmoved, item, vlmax32);
                    vint32m1_t d2 = __riscv_vrsub_vx_i32m1(vmoved, item, vlmax32);
                    vint32m1_t vabs = __riscv_vmax_vv_i32m1(d1, d2, vlmax32);
                    vint64m2_t vabs64 = __riscv_vwadd_vx_i64m2(vabs, 0, vlmax32);
                    vsum = __riscv_vadd_vv_i64m2(vsum, vabs64, vlmax32);

                    p += (ptrdiff_t)vlmax32 * (ptrdiff_t)stride;
                    remaining -= (int)vlmax32;
                } else {
                    vbool32_t m =
                        __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax32);
                    vint32m1_t vmoved = __riscv_vlse32_v_i32m1_m(m, p, byte_stride, vlmax32);
                    vint32m1_t d1 = __riscv_vsub_vx_i32m1(vmoved, item, vlmax32);
                    vint32m1_t d2 = __riscv_vrsub_vx_i32m1(vmoved, item, vlmax32);
                    vint32m1_t vabs = __riscv_vmax_vv_i32m1(d1, d2, vlmax32);
                    vint64m2_t vabs64 = __riscv_vwadd_vx_i64m2(vabs, 0, vlmax32);
                    vsum = __riscv_vadd_vv_i64m2_m(m, vsum, vabs64, vlmax32);
                    break;
                }
            }

            size_t vl64 = __riscv_vsetvl_e64m2(vlmax32);
            vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, (size_t)1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, v0, vl64);
            long tmp = 0;
            __riscv_vse64_v_i64m1(&tmp, vred, (size_t)1);
            cost += (long long)tmp;
        }

        int remaining = shift_count;
        while (remaining > 0) {
            size_t vl32 = __riscv_vsetvl_e32m1((size_t)remaining);
            int j_hi = pos + remaining;
            int src_start = j_hi - (int)vl32;
            int dst_start = src_start + 1;

            vint32m1_t moved_vec =
                __riscv_vlse32_v_i32m1(items + src_start * stride, byte_stride, vl32);
            __riscv_vsse32_v_i32m1(items + dst_start * stride, byte_stride, moved_vec, vl32);

            remaining -= (int)vl32;
        }
    }

    items[pos * stride] = item;
    if (move_cost != 0) {
        *move_cost = cost;
    }
    return new_count;
}
