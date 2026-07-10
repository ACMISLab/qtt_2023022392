/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1120
 * Dataset record id: teacher::codenet_27a4e164b6a775be_variant_a::grounded_direct_v1
 * sample_id: codenet_27a4e164b6a775be_variant_a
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
int build_increasing_path(const int *values, int n, int start, int stride, int *flag, long long *delta_sum) {
    if (!values || !flag || n <= 0 || start < 0 || start >= n) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int current = start;
    int visited_count = 0;
    long long local_delta = 0;

    while (current < n) {
        if (flag[current]) {
            break;
        }
        flag[current] = 1;
        visited_count++;

        int next = -1;
        int base = values[current];
        for (int i = current + stride; i < n; i += stride) {
            if (values[i] > base) {
                next = i;
                local_delta += (long long)(values[i] - base);
                break;
            }
        }

        if (next < 0) {
            break;
        }
        current = next;
    }

    if (delta_sum) {
        *delta_sum += local_delta;
    }
    return visited_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_increasing_path(const int *values, int n, int start, int stride, int *flag, long long *delta_sum)
{
    if (!values || !flag || n <= 0 || start < 0 || start >= n) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int current = start;
    int visited_count = 0;
    long long local_delta = 0;

    while (current < n) {
        if (flag[current]) {
            break;
        }
        flag[current] = 1;
        visited_count++;

        int next = -1;
        int base = values[current];
        int pos = current + stride;

        if (pos < n) {
            int remaining = ((n - pos - 1) / stride) + 1;
            int offset = 0;
            long byte_stride = (long)stride * (long)sizeof(int);

            while (offset < remaining) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - offset));
                const int *chunk_base = values + pos + offset * stride;
                vint32m1_t vvals = __riscv_vlse32_v_i32m1(chunk_base, byte_stride, vl);
                vbool32_t gt_mask = __riscv_vmsgt_vx_i32m1_b32(vvals, base, vl);
                long first = __riscv_vfirst_m_b32(gt_mask, vl);

                if (first >= 0) {
                    int step = offset + (int)first;
                    next = pos + step * stride;
                    local_delta += (long long)(values[next] - base);
                    break;
                }

                offset += (int)vl;
            }
        }

        if (next < 0) {
            break;
        }
        current = next;
    }

    if (delta_sum) {
        *delta_sum += local_delta;
    }
    return visited_count;
}
