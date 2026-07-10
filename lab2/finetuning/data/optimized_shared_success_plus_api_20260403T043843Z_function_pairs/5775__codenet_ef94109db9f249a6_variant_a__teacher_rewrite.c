/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5775
 * Dataset record id: teacher::codenet_ef94109db9f249a6_variant_a::grounded_direct_v1
 * sample_id: codenet_ef94109db9f249a6_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int sum_stride_conditional(const int *arr, int n, int stride, int threshold) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    int acc = 0;
    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v > threshold) {
            acc += v;
        } else {
            acc -= v;
        }
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_stride_conditional(const int *arr, int n, int stride, int threshold)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    for (int base = 0; base < count; base += (int)vl) {
        size_t remaining = (size_t)(count - base);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, (unsigned int)remaining, vl);

        const int32_t *in_ptr = (const int32_t *)(arr + (ptrdiff_t)base * (ptrdiff_t)stride);
        vint32m1_t vx = __riscv_vlse32_v_i32m1_m(m, in_ptr, byte_stride, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, threshold, vl);
        vint32m1_t vneg = __riscv_vmul_vx_i32m1(vx, -1, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vneg, vx, m_gt, vl);

        vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vsel, vl);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
