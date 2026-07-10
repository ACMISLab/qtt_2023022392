/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1865
 * Dataset record id: teacher::codenet_42bbe3d5da240403_variant_a::grounded_direct_v1
 * sample_id: codenet_42bbe3d5da240403_variant_a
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
int stride_masked_sum(const int *input, int n, int stride, int threshold, int *mask) {
    int i;
    int sum = 0;

    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    mask[0] = 0;
    if (n > 1) {
        mask[1] = 0;
    }

    for (i = stride; i < n; i += stride) {
        if (input[i] >= threshold) {
            mask[i] = 0;
        }
    }

    for (i = 0; i < n; ++i) {
        if (mask[i]) {
            sum += input[i];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_masked_sum(const int *input, int n, int stride, int threshold, int *mask)
{
    int i;

    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(mask + i, vones, vl);
        i += (int)vl;
    }

    mask[0] = 0;
    if (n > 1) {
        mask[1] = 0;
    }

    if (stride < n) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int count = (n - 1) / stride;
        int done = 0;

        while (done < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
            const int *in_ptr = input + stride + done * stride;
            int *mask_ptr = mask + stride + done * stride;

            vint32m1_t vin = __riscv_vlse32_v_i32m1(in_ptr, (ptrdiff_t)byte_stride, vl);
            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vin, threshold, vl);
            __riscv_vsse32_v_i32m1_m(m_ge, (int32_t *)mask_ptr, byte_stride,
                                     __riscv_vmv_v_x_i32m1(0, vl), vl);

            done += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    int vlmax_i = (int)vlmax;
    if (vlmax_i <= 0) {
        int sum = 0;
        for (i = 0; i < n; ++i) {
            if (mask[i]) {
                sum += input[i];
            }
        }
        return sum;
    }

    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int base = 0; base < n; base += vlmax_i) {
        uint32_t remaining = (uint32_t)(n - base);
        vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

        vint32m1_t vin = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(input + base), vlmax);
        vint32m1_t vmask = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(mask + base), vlmax);
        vbool32_t m_keep = __riscv_vmand_mm_b32(active, __riscv_vmsne_vx_i32m1_b32(vmask, 0, vlmax), vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(m_keep, vacc, vin, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
