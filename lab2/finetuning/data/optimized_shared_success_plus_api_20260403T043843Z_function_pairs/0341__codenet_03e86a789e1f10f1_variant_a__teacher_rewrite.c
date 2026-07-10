/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0341
 * Dataset record id: teacher::codenet_03e86a789e1f10f1_variant_a::grounded_direct_v1
 * sample_id: codenet_03e86a789e1f10f1_variant_a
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
long long balance_strided_window(int *arr, int n, int stride, int max_gap)
{
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (max_gap < 0) max_gap = 0;

    for (int offset = 0; offset < stride && offset + stride < n; ++offset) {
        for (int i = offset; i + stride < n; i += stride) {
            int *left = arr + i;
            int *right = arr + i + stride;
            int diff = *left - *right;

            if (diff > max_gap) {
                int move = (diff - max_gap + 1) / 2;
                *left -= move;
                *right += move;
            } else if (-diff > max_gap) {
                int move = (-diff - max_gap + 1) / 2;
                *left += move;
                *right -= move;
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        if (arr[i] < 0) arr[i] = 0;
        sum += (long long)arr[i];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long balance_strided_window(int *arr, int n, int stride, int max_gap)
{
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (max_gap < 0) max_gap = 0;

    for (int offset = 0; offset < stride && offset + stride < n; ++offset) {
        for (int i = offset; i + stride < n; i += stride) {
            int *left = arr + i;
            int *right = arr + i + stride;
            int diff = *left - *right;

            if (diff > max_gap) {
                int move = (diff - max_gap + 1) / 2;
                *left -= move;
                *right += move;
            } else if (-diff > max_gap) {
                int move = (-diff - max_gap + 1) / 2;
                *left += move;
                *right -= move;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(arr + i, vlmax);
        v = __riscv_vmax_vx_i32m1(v, 0, vlmax);
        __riscv_vse32_v_i32m1(arr + i, v, vlmax);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
    }
    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(arr + i, vl);
        v = __riscv_vmax_vx_i32m1(v, 0, vl);
        __riscv_vse32_v_i32m1(arr + i, v, vl);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
    }

    int64_t partial[1];
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    __riscv_vse64_v_i64m1(partial, vred, 1);
    return (long long)partial[0];
}
