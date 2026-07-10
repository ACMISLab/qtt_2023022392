/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4861
 * Dataset record id: teacher::codenet_be31fe9b1ee22cfd_variant_a::grounded_direct_v1
 * sample_id: codenet_be31fe9b1ee22cfd_variant_a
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
int fill_next_greater_gap_delta(const int *values, int n, int step, int *delta_out)
{
    if (values == NULL || delta_out == NULL || n <= 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    int total_delta = 0;
    for (int i = 0; i < n; ++i) {
        int base = values[i];
        int delta = 0;

        for (int j = i + step; j < n; j += step) {
            int candidate = *(values + j);
            if (candidate > base) {
                delta = candidate - base;
                break;
            }
        }

        *(delta_out + i) = delta;
        total_delta += delta;
    }

    return total_delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_next_greater_gap_delta(const int *values, int n, int step, int *delta_out)
{
    if (values == NULL || delta_out == NULL || n <= 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    int total_delta = 0;
    long stride_bytes = (long)step * (long)sizeof(*values);

    for (int i = 0; i < n; ++i) {
        int base = values[i];
        int delta = 0;

        for (int j = i + step; j < n;) {
            int remaining_i = n - j;
            size_t remaining = ((size_t)remaining_i + (size_t)step - 1) / (size_t)step;
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vint32m1_t vcand = __riscv_vlse32_v_i32m1(values + j, stride_bytes, vl);
            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vcand, base, vl);
            long first = __riscv_vfirst_m_b32(mgt, vl);
            if (first >= 0) {
                vint32m1_t vhit = __riscv_vslidedown_vx_i32m1(vcand, (size_t)first, vl);
                int cand = __riscv_vmv_x_s_i32m1_i32(vhit);
                delta = cand - base;
                break;
            }

            j += (int)vl * step;
        }

        delta_out[i] = delta;
        total_delta += delta;
    }

    return total_delta;
}
