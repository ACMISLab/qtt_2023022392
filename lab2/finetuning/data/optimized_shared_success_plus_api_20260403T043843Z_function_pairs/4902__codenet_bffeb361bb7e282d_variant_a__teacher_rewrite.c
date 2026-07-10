/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4902
 * Dataset record id: teacher::codenet_bffeb361bb7e282d_variant_a::grounded_direct_v1
 * sample_id: codenet_bffeb361bb7e282d_variant_a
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
int collect_duplicate_runs_strided(const int *nums, int nums_size, int stride, int *dup_vals, int *dup_counts, int out_cap, long long *score)
{
    int stored = 0;
    long long acc = 0;

    if (nums_size <= 0 || stride <= 0 || out_cap < 0) {
        if (score) {
            *score = 0;
        }
        return 0;
    }

    for (int i = 0; i < nums_size; ) {
        int value = nums[i * stride];
        int run_len = 1;
        int j;

        for (j = i + 1; j < nums_size; ++j) {
            if (nums[j * stride] != value) {
                break;
            }
            run_len++;
        }

        if (run_len >= 2) {
            if (stored < out_cap && dup_vals && dup_counts) {
                dup_vals[stored] = value;
                dup_counts[stored] = run_len;
                stored++;
            }
            acc += (long long)value * run_len;
        } else {
            acc -= value;
        }

        i = j;
    }

    if (score) {
        *score = acc;
    }

    return stored;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_duplicate_runs_strided(const int *nums, int nums_size, int stride, int *dup_vals, int *dup_counts, int out_cap, long long *score)
{
    int stored = 0;
    long long acc = 0;

    if (nums_size <= 0 || stride <= 0 || out_cap < 0) {
        if (score) {
            *score = 0;
        }
        return 0;
    }

    const size_t stride_sz = (size_t)stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < nums_size;) {
        int value = nums[(size_t)i * stride_sz];
        int run_len = 1;
        int j = i + 1;

        while (j < nums_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nums_size - j));
            const int *base = nums + (size_t)j * stride_sz;
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t neq = __riscv_vmsne_vx_i32m1_b32(v, value, vl);
            long first_neq = __riscv_vfirst_m_b32(neq, vl);

            if (first_neq >= 0) {
                run_len += (int)first_neq;
                j += (int)first_neq;
                break;
            }

            run_len += (int)vl;
            j += (int)vl;
        }

        if (run_len >= 2) {
            if (stored < out_cap && dup_vals && dup_counts) {
                dup_vals[stored] = value;
                dup_counts[stored] = run_len;
                stored++;
            }
            acc += (long long)value * (long long)run_len;
        } else {
            acc -= (long long)value;
        }

        i = j;
    }

    if (score) {
        *score = acc;
    }

    return stored;
}
