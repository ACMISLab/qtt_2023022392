/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6086
 * Dataset record id: teacher::codenet_5fcfbed2b92b39a8_variant_a::whitelist_strict_v1
 * sample_id: codenet_5fcfbed2b92b39a8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
int reduce_stride_update(const int *arr, int n, int stride, int threshold) {
    int i = 0;
    int sum = 0;
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    while (i < n) {
        int v = *(arr + i);
        if (v > threshold) {
            sum += v;
        } else {
            sum -= arr[i];
        }
        i += stride;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_update(const int *arr, int n, int stride, int threshold)
{
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        const int remaining = ((n - 1 - i) / stride) + 1;
        const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        const vint32m1_t vs = __riscv_vlse32_v_i32m1(arr + i, byte_stride, vl);
        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vs, threshold, vl);
        const vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vs, 0, vl);
        const vint32m1_t vterm = __riscv_vmerge_vvm_i32m1(vneg, vs, m_gt, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vterm, vl);

        i += (int)(vl * (size_t)stride);
    }

    __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
