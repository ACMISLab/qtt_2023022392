/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7041
 * Dataset record id: teacher::codenet_b7bfdabd9277367b_variant_a::grounded_direct_v1
 * sample_id: codenet_b7bfdabd9277367b_variant_a
 * split: val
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
int find_max_on_right_chain(const int *values, const int *right_index, int n, int start, int *max_index) {
    if (max_index != 0) {
        *max_index = -1;
    }
    if (values == 0 || right_index == 0 || n <= 0 || start < 0 || start >= n) {
        return 0;
    }

    int idx = start;
    int max_val = *(values + idx);
    int steps = 0;

    while (idx >= 0 && idx < n && steps < n) {
        int current = *(values + idx);
        if (current >= max_val) {
            max_val = current;
            if (max_index != 0) {
                *max_index = idx;
            }
        }
        idx = *(right_index + idx);
        steps++;
    }

    return max_val;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_max_on_right_chain(const int *values, const int *right_index, int n, int start, int *max_index)
{
    if (max_index != 0) {
        *max_index = -1;
    }
    if (values == 0 || right_index == 0 || n <= 0 || start < 0 || start >= n) {
        return 0;
    }

    int idx = start;
    int steps = 0;
    int chain_values[n];
    int chain_indices[n];

    while ((unsigned)idx < (unsigned)n && steps < n) {
        chain_values[steps] = values[idx];
        chain_indices[steps] = idx;
        idx = right_index[idx];
        ++steps;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)steps);
    vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax);

    for (int i = 0; i < steps; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - i));
        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(chain_values + i), vl);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vcur, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vinit, vlmax);
    int max_val = __riscv_vmv_x_s_i32m1_i32(vred);

    if (max_index != 0) {
        int last = -1;
        for (int i = 0; i < steps; ++i) {
            if (chain_values[i] == max_val) {
                last = chain_indices[i];
            }
        }
        *max_index = last;
    }

    return max_val;
}
