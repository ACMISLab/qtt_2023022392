/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2069
 * Dataset record id: teacher::codenet_4a5b8d4222e83f48_variant_a::grounded_direct_v1
 * sample_id: codenet_4a5b8d4222e83f48_variant_a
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
int count_strided_k_sum_matches(const int *data, int n, int k, int stride, int target) {
    if (data == 0 || n <= 0 || k <= 0 || k > n || stride <= 0 || k > 64) {
        return 0;
    }

    int index_stack[64];
    int sum_stack[65];
    int depth = 0;
    int next_index = 0;
    int matches = 0;

    sum_stack[0] = 0;

    while (depth >= 0) {
        if (depth == k) {
            if (sum_stack[depth] == target) {
                matches++;
            }
            depth--;
            if (depth >= 0) {
                next_index = index_stack[depth] + 1;
            }
            continue;
        }

        int max_index = n - (k - depth);
        int pushed = 0;

        for (int i = next_index; i <= max_index; ++i) {
            int value = *(data + i * stride);
            int partial = sum_stack[depth] + value;

            if (depth + 1 < k || partial == target) {
                index_stack[depth] = i;
                sum_stack[depth + 1] = partial;
                next_index = i + 1;
                depth++;
                pushed = 1;
                break;
            }
        }

        if (!pushed) {
            depth--;
            if (depth >= 0) {
                next_index = index_stack[depth] + 1;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum_matches(const int *data, int n, int k, int stride, int target)
{
    if (data == 0 || n <= 0 || k <= 0 || k > n || stride <= 0 || k > 64) {
        return 0;
    }

    int index_stack[64];
    int sum_stack[65];
    int depth = 0;
    int next_index = 0;
    int matches = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    sum_stack[0] = 0;

    while (depth >= 0) {
        if (depth == k) {
            if (sum_stack[depth] == target) {
                matches++;
            }
            depth--;
            if (depth >= 0) {
                next_index = index_stack[depth] + 1;
            }
            continue;
        }

        int max_index = n - (k - depth);
        int pushed = 0;

        if (depth + 1 < k) {
            int i = next_index;
            if (i <= max_index) {
                int value = *(data + (ptrdiff_t)i * (ptrdiff_t)stride);
                int partial = sum_stack[depth] + value;
                index_stack[depth] = i;
                sum_stack[depth + 1] = partial;
                next_index = i + 1;
                depth++;
                pushed = 1;
            }
        } else {
            int base_sum = sum_stack[depth];
            int i = next_index;

            while (i <= max_index) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(max_index - i + 1));
                vint32m1_t vvals =
                    __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
                vint32m1_t vpartials = __riscv_vadd_vx_i32m1(vvals, base_sum, vl);

                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vpartials, target, vl);
                long first = __riscv_vfirst_m_b32(m, vl);
                if (first >= 0) {
                    int found_i = i + (int)first;
                    index_stack[depth] = found_i;
                    sum_stack[depth + 1] = target;
                    next_index = found_i + 1;
                    depth++;
                    pushed = 1;
                    break;
                }

                if (pushed) {
                    break;
                }
                i += (int)vl;
            }
        }

        if (!pushed) {
            depth--;
            if (depth >= 0) {
                next_index = index_stack[depth] + 1;
            }
        }
    }

    return matches;
}
