/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5212
 * Dataset record id: teacher::codenet_ce5dee81e7022b41_variant_a::grounded_direct_v1
 * sample_id: codenet_ce5dee81e7022b41_variant_a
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
int count_strided_window_hits(const int *data, int n, int window, int stride, int target, int *state) {
    if (!data || !state || n <= 0 || window <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        state[i] = 0;
    }

    int valid_windows = n - (window - 1) * stride;
    if (valid_windows <= 0) {
        return 0;
    }

    int hits = 0;
    for (int start = 0; start < valid_windows; ++start) {
        int sum = 0;
        for (int k = 0; k < window; ++k) {
            sum += *(data + start + k * stride);
        }

        if (sum == target) {
            state[start] = 1;
            ++hits;
        } else if (sum > target) {
            state[start] = -1;
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_window_hits(const int *data, int n, int window, int stride, int target, int *state)
{
    if (!data || !state || n <= 0 || window <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(state + i, vzero, vl);
        i += (int)vl;
    }

    int valid_windows = n - (window - 1) * stride;
    if (valid_windows <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl_main = __riscv_vsetvl_e32m1((size_t)window);
    int vl_step = (int)vl_main;
    int hits = 0;
    vint32m1_t vred_zero = __riscv_vmv_v_x_i32m1(0, 1);

    for (int start = 0; start < valid_windows; ++start) {
        const int *base = data + start;
        int k = 0;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_main);
        for (; k + vl_step <= window; k += vl_step) {
            vint32m1_t vs = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)k * (ptrdiff_t)stride, byte_stride, vl_main);
            vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl_main);
        }

        if (k < window) {
            size_t vl_tail = __riscv_vsetvl_e32m1((size_t)(window - k));
            vint32m1_t vt = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)k * (ptrdiff_t)stride, byte_stride, vl_tail);
            vacc = __riscv_vadd_vv_i32m1(vacc, vt, vl_tail);
        }

        vint32m1_t vsum_v = __riscv_vredsum_vs_i32m1_i32m1(vacc, vred_zero, vl_main);
        int32_t sum;
        __riscv_vse32_v_i32m1(&sum, vsum_v, 1);

        if (sum == target) {
            state[start] = 1;
            ++hits;
        } else if (sum > target) {
            state[start] = -1;
        }
    }

    return hits;
}
