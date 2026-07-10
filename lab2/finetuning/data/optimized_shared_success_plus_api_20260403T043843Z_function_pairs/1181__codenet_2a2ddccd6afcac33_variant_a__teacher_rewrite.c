/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1181
 * Dataset record id: teacher::codenet_2a2ddccd6afcac33_variant_a::grounded_direct_v1
 * sample_id: codenet_2a2ddccd6afcac33_variant_a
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
int count_stride_bounded_combinations(const int *arr, int n, int stride, int pick_count, int max_sum) {
    if (arr == 0 || n <= 0 || stride <= 0 || pick_count <= 0) {
        return 0;
    }
    if (pick_count > 64) {
        pick_count = 64;
    }

    int chosen_idx[64];
    int next_idx[64];
    int depth = 0;
    int total = 0;
    long long current_sum = 0;

    next_idx[0] = 0;
    while (depth >= 0) {
        if (depth == pick_count) {
            total++;
            depth--;
            if (depth >= 0) {
                current_sum -= arr[chosen_idx[depth]];
            }
            continue;
        }

        int advanced = 0;
        for (int i = next_idx[depth]; i < n; i += stride) {
            if (depth > 0) {
                int prev = chosen_idx[depth - 1];
                if (i <= prev || arr[i] <= arr[prev]) {
                    continue;
                }
            }

            if (current_sum + arr[i] > (long long)max_sum) {
                continue;
            }

            chosen_idx[depth] = i;
            next_idx[depth] = i + stride;
            current_sum += arr[i];
            depth++;
            if (depth < pick_count) {
                next_idx[depth] = i + stride;
            }
            advanced = 1;
            break;
        }

        if (!advanced) {
            next_idx[depth] = 0;
            depth--;
            if (depth >= 0) {
                current_sum -= arr[chosen_idx[depth]];
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_bounded_combinations(const int *arr, int n, int stride, int pick_count, int max_sum)
{
    if (arr == 0 || n <= 0 || stride <= 0 || pick_count <= 0) {
        return 0;
    }
    if (pick_count > 64) {
        pick_count = 64;
    }

    int chosen_idx[64];
    int next_idx[64];
    int depth = 0;
    int total = 0;
    long long current_sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    next_idx[0] = 0;
    while (depth >= 0) {
        if (depth == pick_count) {
            total++;
            depth--;
            if (depth >= 0) {
                current_sum -= arr[chosen_idx[depth]];
            }
            continue;
        }

        int advanced = 0;
        int i = next_idx[depth];
        int has_prev = depth > 0;
        int prev = 0;
        int prev_value = 0;
        if (has_prev) {
            prev = chosen_idx[depth - 1];
            prev_value = arr[prev];
        }

        long long room_ll = (long long)max_sum - current_sum;
        if (room_ll >= (long long)INT32_MIN) {
            int32_t room_i32 = (room_ll > (long long)INT32_MAX) ? (int32_t)INT32_MAX : (int32_t)room_ll;
            while (i < n) {
                int remaining = ((n - 1 - i) / stride) + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(arr + i), byte_stride, vl);
                vbool32_t m = __riscv_vmsle_vx_i32m1_b32(vs, room_i32, vl);
                if (has_prev) {
                    vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vs, (int32_t)prev_value, vl);
                    m = __riscv_vmand_mm_b32(m, m_gt, vl);
                }

                long first = __riscv_vfirst_m_b32(m, vl);
                if (first >= 0) {
                    int idx = i + (int)first * stride;
                    int value = arr[idx];
                    chosen_idx[depth] = idx;
                    next_idx[depth] = idx + stride;
                    current_sum += (long long)value;
                    depth++;
                    if (depth < pick_count) {
                        next_idx[depth] = idx + stride;
                    }
                    advanced = 1;
                    break;
                }

                i += (int)vl * stride;
            }
        }

        if (!advanced) {
            next_idx[depth] = 0;
            depth--;
            if (depth >= 0) {
                current_sum -= arr[chosen_idx[depth]];
            }
        }
    }

    return total;
}
