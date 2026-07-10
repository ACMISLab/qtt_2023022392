/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3953
 * Dataset record id: teacher::codenet_96f7e52c4ad44c15_variant_a::grounded_direct_v1
 * sample_id: codenet_96f7e52c4ad44c15_variant_a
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
int select_strided_peak_window(const int *values, int length, int stride, int window, int threshold, int *best_start) {
    if (values == 0 || best_start == 0 || length <= 0 || stride <= 0 || window <= 0 || window > length) {
        return 0;
    }

    int sum = 0;
    for (int i = 0; i < window; ++i) {
        sum += values[i * stride];
    }

    int best_sum = 0;
    int best_pos = -1;
    if (sum >= threshold) {
        best_sum = sum;
        best_pos = 0;
    }

    for (int i = window; i < length; ++i) {
        sum += values[i * stride];
        sum -= values[(i - window) * stride];

        if (sum >= threshold && (best_pos < 0 || sum > best_sum)) {
            best_sum = sum;
            best_pos = i - window + 1;
        }
    }

    *best_start = best_pos;
    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_strided_peak_window(const int *values, int length, int stride, int window, int threshold, int *best_start)
{
    if (values == 0 || best_start == 0 || length <= 0 || stride <= 0 || window <= 0 || window > length) {
        return 0;
    }

    int sum = 0;

    ptrdiff_t stride_elems = (ptrdiff_t)stride;
    ptrdiff_t byte_stride = stride_elems * (ptrdiff_t)sizeof(int);

    size_t w = (size_t)window;
    size_t vlmax = __riscv_vsetvl_e32m1(w);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t wi = 0;
    size_t w_full = (w / vlmax) * vlmax;
    while (wi < w_full) {
        const int32_t *base = (const int32_t *)(values + (ptrdiff_t)wi * stride_elems);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vs, vlmax);
        wi += vlmax;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t partial = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&partial, vred, vl1);
    sum = (int)partial;

    for (; wi < w; ++wi) {
        sum += values[(ptrdiff_t)wi * stride_elems];
    }

    int best_sum = 0;
    int best_pos = -1;
    if (sum >= threshold) {
        best_sum = sum;
        best_pos = 0;
    }

    const int *pin = values + (ptrdiff_t)window * stride_elems;
    const int *pout = values;
    for (int i = window; i < length; ++i) {
        sum += *pin;
        sum -= *pout;

        if (sum >= threshold && (best_pos < 0 || sum > best_sum)) {
            best_sum = sum;
            best_pos = i - window + 1;
        }

        pin += stride_elems;
        pout += stride_elems;
    }

    *best_start = best_pos;
    return best_sum;
}
