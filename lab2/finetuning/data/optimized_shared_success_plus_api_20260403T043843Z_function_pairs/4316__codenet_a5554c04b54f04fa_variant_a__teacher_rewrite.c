/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4316
 * Dataset record id: teacher::codenet_a5554c04b54f04fa_variant_a::grounded_direct_v1
 * sample_id: codenet_a5554c04b54f04fa_variant_a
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
int count_bounded_strided_windows(const int *data, int logical_len, int stride, int window, int low, int high, int *window_flag) {
    if (!data || !window_flag || logical_len <= 0 || stride <= 0 || window <= 0 || window > logical_len) {
        return 0;
    }

    int matches = 0;
    int out_len = logical_len - window + 1;

    for (int i = 0; i < out_len; ++i) {
        int sum = 0;
        const int *base = data + i * stride;

        for (int j = 0; j < window; ++j) {
            sum += base[j * stride];
        }

        if (low <= sum && sum <= high) {
            window_flag[i] = 1;
            matches += 1;
        } else {
            window_flag[i] = 0;
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_bounded_strided_windows(const int *data, int logical_len, int stride, int window, int low, int high, int *window_flag)
{
    if (!data || !window_flag || logical_len <= 0 || stride <= 0 || window <= 0 || window > logical_len) {
        return 0;
    }

    int matches = 0;
    int out_len = logical_len - window + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)window);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < out_len; ++i) {
        const int *base = data + i * stride;
        vint32m1_t vacc = vzero;

        for (int j = 0; j < window; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(window - j));
            vint32m1_t vs = __riscv_vlse32_v_i32m1(base + j * stride, byte_stride, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
            j += (int)vl;
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t sum32 = 0;
        __riscv_vse32_v_i32m1(&sum32, red, 1);
        int sum = (int)sum32;

        if (low <= sum && sum <= high) {
            window_flag[i] = 1;
            matches += 1;
        } else {
            window_flag[i] = 0;
        }
    }

    return matches;
}
