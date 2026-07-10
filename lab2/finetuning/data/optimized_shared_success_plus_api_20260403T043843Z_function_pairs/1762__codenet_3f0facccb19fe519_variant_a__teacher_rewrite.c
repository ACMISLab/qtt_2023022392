/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1762
 * Dataset record id: teacher::codenet_3f0facccb19fe519_variant_a::grounded_direct_v1
 * sample_id: codenet_3f0facccb19fe519_variant_a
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
int update_and_reduce_stride(int *arr, int n, int stride, int bias) {
    int i = 0;
    int acc = 0;
    if (stride <= 0) {
        return 0;
    }
    while (i < n) {
        int v = *(arr + i);
        if ((v & 1) == 0) {
            arr[i] = v + bias;
        } else {
            arr[i] = v - bias;
        }
        acc += arr[i];
        i += stride;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_and_reduce_stride(int *arr, int n, int stride, int bias)
{
    if (stride <= 0) {
        return 0;
    }

    int count = 0;
    if (n > 0) {
        count = (n - 1) / stride + 1;
    }
    if (count <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m4((size_t)count);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);

    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int k = 0; k < count; k += (int)vlmax) {
        const int remaining = count - k;
        const vbool8_t mask =
            __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)remaining, vlmax);
        int *base = arr + (ptrdiff_t)k * (ptrdiff_t)stride;

        const vint32m4_t v = __riscv_vlse32_v_i32m4_m(mask, base, byte_stride, vlmax);
        const vint32m4_t vand1 = __riscv_vand_vx_i32m4(v, 1, vlmax);
        const vbool8_t modd = __riscv_vmsne_vx_i32m4_b8(vand1, 0, vlmax);

        const vint32m4_t vadd = __riscv_vadd_vx_i32m4(v, bias, vlmax);
        const vint32m4_t vsub = __riscv_vsub_vx_i32m4(v, bias, vlmax);
        const vint32m4_t vnew = __riscv_vmerge_vvm_i32m4(vadd, vsub, modd, vlmax);

        __riscv_vsse32_v_i32m4_m(mask, base, byte_stride, vnew, vlmax);
        vacc = __riscv_vadd_vv_i32m4_m(mask, vacc, vnew, vlmax);
    }

    size_t vl1 = __riscv_vsetvl_e32m1(1);
    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, vl1);
    vint32m1_t vreduced = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero1, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vreduced, vl1);
    return (int)out[0];
}
