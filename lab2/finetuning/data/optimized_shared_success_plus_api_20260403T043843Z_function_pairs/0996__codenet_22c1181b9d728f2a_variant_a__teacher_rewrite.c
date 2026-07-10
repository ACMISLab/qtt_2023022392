/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0996
 * Dataset record id: teacher::codenet_22c1181b9d728f2a_variant_a::grounded_direct_v1
 * sample_id: codenet_22c1181b9d728f2a_variant_a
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
long long choose_min_cost_strided_split(const int *values, int left, int right, int stride, int *best_split) {
    if (values == 0 || best_split == 0 || stride <= 0 || left < 0 || right - left < 2) {
        return -1;
    }

    long long min_cost = 0;
    int has_candidate = 0;

    for (int k = left + 1; k <= right - 1; ++k) {
        long long left_sum = 0;
        long long right_sum = 0;

        for (int i = left; i <= k; ++i) {
            left_sum += (long long)values[i * stride];
        }

        for (int j = k; j <= right; ++j) {
            right_sum += (long long)values[j * stride];
        }

        long long diff = left_sum - right_sum;
        if (diff < 0) {
            diff = -diff;
        }

        long long boundary_cost =
            (long long)values[left * stride] *
            (long long)values[k * stride] *
            (long long)values[right * stride];

        long long cost = diff + boundary_cost;

        if (!has_candidate || cost < min_cost) {
            min_cost = cost;
            *best_split = k;
            has_candidate = 1;
        }
    }

    return has_candidate ? min_cost : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long choose_min_cost_strided_split(const int *values, int left, int right, int stride, int *best_split)
{
    if (values == 0 || best_split == 0 || stride <= 0 || left < 0 || right - left < 2) {
        return -1;
    }

    int n = right - left + 1;
    int64_t seq[n];
    for (int i = 0; i < n; ++i) {
        seq[i] = (int64_t)values[(left + i) * stride];
    }

    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t v = __riscv_vle64_v_i64m1(seq + i, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
        i += (int)vl;
    }
    vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(vacc, z, vlmax);
    long long total_sum = (long long)__riscv_vmv_x_s_i64m1_i64(red);

    long long min_cost = 0;
    int has_candidate = 0;
    long long left_value = (long long)seq[0];
    long long right_value = (long long)seq[n - 1];
    long long left_sum = (long long)seq[0];

    for (int k = left + 1; k <= right - 1; ++k) {
        int local_k = k - left;
        long long mid_value = (long long)seq[local_k];
        left_sum += mid_value;
        long long right_sum = total_sum - left_sum + mid_value;

        long long diff = left_sum - right_sum;
        if (diff < 0) {
            diff = -diff;
        }

        long long boundary_cost = left_value * mid_value * right_value;
        long long cost = diff + boundary_cost;

        if (!has_candidate || cost < min_cost) {
            min_cost = cost;
            *best_split = k;
            has_candidate = 1;
        }
    }

    return has_candidate ? min_cost : -1;
}
