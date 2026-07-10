/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1545
 * Dataset record id: teacher::codenet_3744494e5856f75e_variant_a::grounded_direct_v1
 * sample_id: codenet_3744494e5856f75e_variant_a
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
int conditional_stride_reduce(int *arr, int n, int stride, int bias) {
    int i = 0;
    int total = 0;
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    while (i < n) {
        int cur = *(arr + i);
        if ((cur & 1) == 0) {
            cur += bias;
        } else {
            cur -= bias;
        }
        arr[i] = cur;
        if (cur >= 0) {
            total += cur;
        } else {
            total -= cur;
        }
        i += stride;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int conditional_stride_reduce(int *arr, int n, int stride, int bias)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int64_t n64 = (int64_t)n;
    int64_t s64 = (int64_t)stride;
    int count = (int)((n64 + s64 - 1) / s64);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    int k = 0;
    while (k < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

        const int32_t *base = (const int32_t *)arr + (ptrdiff_t)k * (ptrdiff_t)stride;
        int32_t *out_base = (int32_t *)arr + (ptrdiff_t)k * (ptrdiff_t)stride;

        vint32m1_t vcur = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vodd = __riscv_vand_vx_i32m1(vcur, 1, vl);
        vint32m1_t vtwos = __riscv_vmul_vx_i32m1(vodd, 2, vl);
        vint32m1_t vfactor = __riscv_vsub_vv_i32m1(vone, vtwos, vl);
        vint32m1_t vdelta = __riscv_vmul_vx_i32m1(vfactor, (int32_t)bias, vl);
        vint32m1_t vnew = __riscv_vadd_vv_i32m1(vcur, vdelta, vl);

        __riscv_vsse32_v_i32m1(out_base, byte_stride, vnew, vl);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vnew, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vnew, vneg, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vabs, vl);

        k += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
