/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6791
 * Dataset record id: teacher::codenet_4dc4227e6d277c2a_variant_a::grounded_direct_v1
 * sample_id: codenet_4dc4227e6d277c2a_variant_a
 * split: val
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
void stride_bucket_rank_reduce(const int *arr, int n, int stride, int place, int range, int gate, int *output, int *freq, long long *bucket_reduce) {
    if (!arr || !output || !freq || !bucket_reduce) return;
    if (n <= 0 || stride <= 0 || place == 0 || range <= 0) return;

    for (int b = 0; b < range; ++b) {
        freq[b] = 0;
        bucket_reduce[b] = 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = arr[i * stride];
        int digit = (v / place) % range;
        if (digit < 0) digit += range;
        freq[digit] += 1;

        if (v > gate) {
            bucket_reduce[digit] += (long long)(v - gate);
        } else {
            bucket_reduce[digit] -= (long long)(gate - v);
        }
    }

    int write_base = 0;
    for (int b = 0; b < range; ++b) {
        int c = freq[b];
        freq[b] = write_base;
        write_base += c;
    }

    for (int i = 0; i < n; ++i) {
        int v = arr[i * stride];
        int digit = (v / place) % range;
        if (digit < 0) digit += range;
        int pos = freq[digit];
        output[pos] = v;
        freq[digit] = pos + 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void stride_bucket_rank_reduce(const int *arr, int n, int stride, int place, int range, int gate, int *output, int *freq, long long *bucket_reduce)
{
    if (!arr || !output || !freq || !bucket_reduce) return;
    if (n <= 0 || stride <= 0 || place == 0 || range <= 0) return;

    for (int b = 0; b < range; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(range - b));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(freq + b), vz, vl);
        b += (int)vl;
    }

    for (int b = 0; b < range; ) {
        size_t vl64 = __riscv_vsetvl_e64m1((size_t)(range - b));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl64);
        __riscv_vse64_v_i64m1((int64_t *)(bucket_reduce + b), vz, vl64);
        b += (int)vl64;
    }

    for (int i = 0; i < n; ++i) {
        int v = arr[(ptrdiff_t)i * (ptrdiff_t)stride];
        int digit = (v / place) % range;
        if (digit < 0) digit += range;
        freq[digit] += 1;

        if (v > gate) {
            bucket_reduce[digit] += (long long)(v - gate);
        } else {
            bucket_reduce[digit] -= (long long)(gate - v);
        }
    }

    int write_base = 0;
    for (int b = 0; b < range; ++b) {
        int c = freq[b];
        freq[b] = write_base;
        write_base += c;
    }

    for (int i = 0; i < n; ++i) {
        int v = arr[(ptrdiff_t)i * (ptrdiff_t)stride];
        int digit = (v / place) % range;
        if (digit < 0) digit += range;
        int pos = freq[digit];
        output[pos] = v;
        freq[digit] = pos + 1;
    }
}
