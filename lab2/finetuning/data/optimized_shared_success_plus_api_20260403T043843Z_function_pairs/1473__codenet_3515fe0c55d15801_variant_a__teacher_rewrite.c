/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1473
 * Dataset record id: teacher::codenet_3515fe0c55d15801_variant_a::grounded_direct_v1
 * sample_id: codenet_3515fe0c55d15801_variant_a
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
int conditional_stride_sum(const int *arr, int n, int stride, int threshold, int *out_sum)
{
    int idx = 0;
    int sum = 0;
    if (arr == 0 || out_sum == 0 || n <= 0 || stride <= 0)
        return 0;
    while (idx < n)
    {
        int v = *(arr + idx);
        if (v > threshold)
            sum += v;
        else
            sum -= v;
        idx += stride;
    }
    *out_sum = sum;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int conditional_stride_sum(const int *arr, int n, int stride, int threshold, int *out_sum)
{
    if (arr == 0 || out_sum == 0 || n <= 0 || stride <= 0)
        return 0;

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int *base = arr + (ptrdiff_t)((long long)i * (long long)stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vs, threshold, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vs, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vneg, vs, mpos, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vsum);
    *out_sum = sum;
    return 1;
}
