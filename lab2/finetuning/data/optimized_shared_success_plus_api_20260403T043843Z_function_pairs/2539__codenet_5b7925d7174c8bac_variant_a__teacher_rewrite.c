/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2539
 * Dataset record id: teacher::codenet_5b7925d7174c8bac_variant_a::grounded_direct_v1
 * sample_id: codenet_5b7925d7174c8bac_variant_a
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
int apply_strided_budget_adjustment(const int *input, int n, int stride, int less, int sum, int *output) {
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || less < 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        output[i] = input[i];
    }

    for (int idx = 0; idx < n; idx += stride) {
        const int *cur = input + idx;
        int best = -1;
        for (int d = less; d < 10; ++d) {
            if (*cur - d >= 0 && sum - d >= 0) {
                best = d;
                break;
            }
        }
        if (best >= 0) {
            output[idx] = *cur - best;
            sum -= best;
        }
    }

    int reduced = 0;
    for (int i = 0; i < n; ++i) {
        if (i > 0 && output[i] > output[i - 1] + 16) {
            output[i] = output[i - 1] + 16;
        }
        reduced += output[i];
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_strided_budget_adjustment(const int *input, int n, int stride, int less, int sum, int *output)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || less < 0) {
        return -1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t v = __riscv_vle32_v_i32m4(input + i, vl);
        __riscv_vse32_v_i32m4(output + i, v, vl);
        i += (int)vl;
    }

    if (less > 0 && less < 10) {
        for (int idx = 0; idx < n; idx += stride) {
            int cur = input[idx];
            if (cur >= less && sum >= less) {
                output[idx] = cur - less;
                sum -= less;
            }
        }
    }

    for (int i = 1; i < n; ++i) {
        int maxv = output[i - 1] + 16;
        if (output[i] > maxv) {
            output[i] = maxv;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(output + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
