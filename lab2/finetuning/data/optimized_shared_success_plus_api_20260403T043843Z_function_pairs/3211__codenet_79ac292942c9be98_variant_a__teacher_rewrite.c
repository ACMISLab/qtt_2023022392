/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3211
 * Dataset record id: teacher::codenet_79ac292942c9be98_variant_a::grounded_direct_v1
 * sample_id: codenet_79ac292942c9be98_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
int build_strided_sorted_links(const float *data, int n, int stride, int *head, int *next, float *min_sum)
{
    if (data == 0 || head == 0 || next == 0 || min_sum == 0 || n < 0 || stride <= 0) {
        return -1;
    }

    int lane = 0;
    while (lane < stride) {
        head[lane] = -1;
        lane++;
    }

    if (n == 0) {
        *min_sum = 0.0f;
        return 0;
    }

    int i = 0;
    while (i < n) {
        next[i] = -1;
        i++;
    }

    int head_updates = 0;
    lane = 0;
    while (lane < stride) {
        int idx = lane;
        while (idx < n) {
            int replacement = idx;
            int t = head[lane];
            int prev = -1;

            while (t != -1 && *(data + t) <= *(data + replacement)) {
                prev = t;
                t = next[t];
            }

            if (prev == -1) {
                next[replacement] = head[lane];
                head[lane] = replacement;
                head_updates++;
            } else {
                next[replacement] = t;
                next[prev] = replacement;
            }

            idx += stride;
        }
        lane++;
    }

    float sum = 0.0f;
    lane = 0;
    while (lane < stride) {
        int first = head[lane];
        if (first != -1) {
            sum += data[first];
        }
        lane++;
    }
    *min_sum = sum;

    return head_updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_sorted_links(const float *data, int n, int stride, int *head, int *next, float *min_sum)
{
    if (data == 0 || head == 0 || next == 0 || min_sum == 0 || n < 0 || stride <= 0) {
        return -1;
    }

    int lane = 0;
    while (lane < stride) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(stride - lane));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(head + lane), vneg1, vl);
        lane += (int)vl;
    }

    if (n == 0) {
        *min_sum = 0.0f;
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(next + i), vneg1, vl);
        i += (int)vl;
    }

    int head_updates = 0;
    for (lane = 0; lane < stride; lane++) {
        for (int idx = lane; idx < n; idx += stride) {
            int replacement = idx;
            float replacement_val = data[replacement];
            int t = head[lane];
            int prev = -1;

            while (t != -1 && data[t] <= replacement_val) {
                prev = t;
                t = next[t];
            }

            if (prev == -1) {
                next[replacement] = head[lane];
                head[lane] = replacement;
                head_updates++;
            } else {
                next[replacement] = t;
                next[prev] = replacement;
            }
        }
    }

    float sum = 0.0f;
    for (lane = 0; lane < stride; lane++) {
        int first = head[lane];
        if (first != -1) {
            sum += data[first];
        }
    }
    *min_sum = sum;

    return head_updates;
}
