/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5867
 * Dataset record id: teacher::codenet_f6fdf59361d489d0_variant_a::grounded_direct_v1
 * sample_id: codenet_f6fdf59361d489d0_variant_a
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
int accumulate_bounded_history(const int *input, int n, int stride, int bias, int *output) {
    if (!input || !output || n <= 0 || stride <= 0) {
        return 0;
    }

    int grand_total = 0;
    for (int i = 0; i < n; ++i) {
        int history_sum = 0;
        int taps = 0;
        int idx = i;

        while (idx >= 0 && taps <= 9) {
            history_sum += input[idx];
            idx -= stride;
            ++taps;
        }

        int updated = history_sum - bias;
        if (updated > 0) {
            output[i] = updated;
            grand_total += updated;
        } else {
            output[i] = 0;
        }
    }

    return grand_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_bounded_history(const int *input, int n, int stride, int bias, int *output)
{
    if (!input || !output || n <= 0 || stride <= 0) {
        return 0;
    }

    int grand_total = 0;

    int prefix = n;
    long long prefix_ll = 9LL * (long long)stride;
    if (prefix_ll > 0 && prefix_ll < (long long)n) {
        prefix = (int)prefix_ll;
    }

    for (int i = 0; i < prefix; ++i) {
        int history_sum = 0;
        int taps = 0;
        int idx = i;

        while (idx >= 0 && taps <= 9) {
            history_sum += input[idx];
            idx -= stride;
            ++taps;
        }

        int updated = history_sum - bias;
        if (updated > 0) {
            output[i] = updated;
            grand_total += updated;
        } else {
            output[i] = 0;
        }
    }

    for (int i = prefix; i < n; ) {
        const int remaining = n - i;
        const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        const size_t vec_len = (size_t)remaining - ((size_t)remaining % vl);

        vint32m1_t vgrand = __riscv_vmv_v_x_i32m1(0, vl);

        for (size_t off = 0; off < vec_len; off += vl) {
            const int ii = i + (int)off;
            const int *base = input + ii;

            vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(base - 0 * stride), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(base - 1 * stride), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(base - 2 * stride), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(base - 3 * stride), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(base - 4 * stride), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(base - 5 * stride), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(base - 6 * stride), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(base - 7 * stride), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(base - 8 * stride), vl), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1((const int32_t *)(base - 9 * stride), vl), vl);

            const vint32m1_t vupdated = __riscv_vsub_vx_i32m1(vsum, bias, vl);
            const vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vupdated, 0, vl);
            const vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vupdated, 0, mpos, vl);

            __riscv_vse32_v_i32m1((int32_t *)(output + ii), vout, vl);
            vgrand = __riscv_vadd_vv_i32m1(vgrand, vout, vl);
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vgrand, vzero, vl);
        grand_total += (int)__riscv_vmv_x_s_i32m1_i32(vred);

        for (int ii = i + (int)vec_len; ii < n; ++ii) {
            int history_sum = 0;
            int idx = ii;
            history_sum += input[idx];
            idx -= stride;
            history_sum += input[idx];
            idx -= stride;
            history_sum += input[idx];
            idx -= stride;
            history_sum += input[idx];
            idx -= stride;
            history_sum += input[idx];
            idx -= stride;
            history_sum += input[idx];
            idx -= stride;
            history_sum += input[idx];
            idx -= stride;
            history_sum += input[idx];
            idx -= stride;
            history_sum += input[idx];
            idx -= stride;
            history_sum += input[idx];

            int updated = history_sum - bias;
            if (updated > 0) {
                output[ii] = updated;
                grand_total += updated;
            } else {
                output[ii] = 0;
            }
        }

        break;
    }

    return grand_total;
}
