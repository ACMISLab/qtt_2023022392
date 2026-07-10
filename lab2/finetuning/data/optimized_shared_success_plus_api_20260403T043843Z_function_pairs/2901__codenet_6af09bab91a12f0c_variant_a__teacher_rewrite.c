/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2901
 * Dataset record id: teacher::codenet_6af09bab91a12f0c_variant_a::grounded_direct_v1
 * sample_id: codenet_6af09bab91a12f0c_variant_a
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
int chase_chain_with_stride_reduce(int *next_idx, const int *values, int n, int start, int stride, int max_steps, int *reduced_sum) {
    if (next_idx == 0 || values == 0 || reduced_sum == 0) return -1;
    if (n <= 0 || start < 0 || start >= n || stride <= 0 || max_steps <= 0) return -1;

    int cur = start;
    int total = 0;
    int steps = 0;

    while (steps < max_steps && cur >= 0 && cur < n) {
        int window_sum = 0;
        int pos = cur;
        int taken = 0;

        while (pos < n && taken < 4) {
            window_sum += values[pos];
            pos += stride;
            ++taken;
        }

        total += window_sum;

        int nxt = next_idx[cur];
        if (nxt < 0 || nxt >= n) {
            *reduced_sum = total;
            return -1;
        }

        if (nxt == cur) {
            break;
        }

        if (window_sum > values[cur]) {
            int nn = next_idx[nxt];
            if (nn >= 0 && nn < n) {
                next_idx[cur] = nn;
            }
        } else if ((window_sum & 1) == 0) {
            next_idx[cur] = cur;
            break;
        }

        cur = next_idx[cur];
        ++steps;
    }

    *reduced_sum = total;
    return (cur >= 0 && cur < n) ? cur : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int chase_chain_with_stride_reduce(int *next_idx, const int *values, int n, int start, int stride, int max_steps, int *reduced_sum)
{
    if (next_idx == 0 || values == 0 || reduced_sum == 0) return -1;
    if (n <= 0 || start < 0 || start >= n || stride <= 0 || max_steps <= 0) return -1;

    int cur = start;
    int total = 0;
    int steps = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (steps < max_steps && cur >= 0 && cur < n) {
        int window_sum = 0;
        int avail = (n - 1 - cur) / stride + 1;
        int count = (avail < 4) ? avail : 4;

        if (count == 1) {
            window_sum = values[cur];
        } else {
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vs = __riscv_vlse32_v_i32m1(values + cur, byte_stride, vl);
            vint32m1_t red =
                __riscv_vredsum_vs_i32m1_i32m1(vs, __riscv_vmv_v_x_i32m1(0, 1), vl);
            window_sum = __riscv_vmv_x_s_i32m1_i32(red);
        }

        total += window_sum;

        int nxt = next_idx[cur];
        if (nxt < 0 || nxt >= n) {
            *reduced_sum = total;
            return -1;
        }

        if (nxt == cur) {
            break;
        }

        if (window_sum > values[cur]) {
            int nn = next_idx[nxt];
            if (nn >= 0 && nn < n) {
                next_idx[cur] = nn;
            }
        } else if ((window_sum & 1) == 0) {
            next_idx[cur] = cur;
            break;
        }

        cur = next_idx[cur];
        ++steps;
    }

    *reduced_sum = total;
    return (cur >= 0 && cur < n) ? cur : -1;
}
