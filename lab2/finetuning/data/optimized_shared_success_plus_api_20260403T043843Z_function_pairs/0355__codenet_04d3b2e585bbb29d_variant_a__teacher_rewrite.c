/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0355
 * Dataset record id: teacher::codenet_04d3b2e585bbb29d_variant_a::grounded_direct_v1
 * sample_id: codenet_04d3b2e585bbb29d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int reduce_stride_conditional(const int *arr, int n, int stride, int threshold)
{
    int i = 0;
    int sum = 0;
    if (stride <= 0)
        stride = 1;
    while (i < n)
    {
        int v = arr[i];
        if (v > threshold)
            sum += v;
        else if (v < -threshold)
            sum -= v;
        i += stride;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_conditional(const int *arr, int n, int stride, int threshold)
{
    int sum = 0;
    if (stride <= 0)
        stride = 1;
    if (n <= 0)
        return 0;

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, threshold, vl);
        int neg_threshold = -threshold;
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, neg_threshold, vl);
        vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, threshold, vl);
        vbool32_t m_lt_eff = __riscv_vmand_mm_b32(m_lt, m_le, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero, v, m_gt, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
        vint32m1_t vnegc = __riscv_vmerge_vvm_i32m1(vzero, vneg, m_lt_eff, vl);
        vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vpos, vnegc, vl);

        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcontrib, acc0, vl);
        int partial[1];
        __riscv_vse32_v_i32m1(partial, red, 1);
        sum += partial[0];

        i += (int)vl;
    }

    return sum;
}
