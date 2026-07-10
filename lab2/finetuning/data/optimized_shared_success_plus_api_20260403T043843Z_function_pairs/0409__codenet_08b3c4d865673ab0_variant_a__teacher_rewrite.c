/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0409
 * Dataset record id: teacher::codenet_08b3c4d865673ab0_variant_a::grounded_direct_v1
 * sample_id: codenet_08b3c4d865673ab0_variant_a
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
int strided_digit_conditional_reduce(const int *arr, int n, int stride, int *state) {
    if (arr == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int total = 0;
    while (idx < n) {
        long long x = *(arr + idx);
        if (x < 0) {
            x = -x;
        }

        int digits = 1;
        while (x >= 10) {
            x /= 10;
            digits++;
        }

        if ((*(arr + idx) % 3) == 0) {
            *(state + idx) += digits;
            total += (*(state + idx) > 0) ? digits : 1;
        } else {
            *(state + idx) -= digits;
            total -= digits;
        }

        idx += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_digit_conditional_reduce(const int *arr, int n, int stride, int *state)
{
    if (arr == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const int *ap = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        int *sp = state + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t va = __riscv_vlse32_v_i32m1(ap, byte_stride, vl);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(sp, byte_stride, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(va, 31, vl);
        vint32m1_t ax = __riscv_vxor_vv_i32m1(va, sign, vl);
        vint32m1_t absbits = __riscv_vsub_vv_i32m1(ax, sign, vl);
        vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(absbits);

        vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(10, vl);

        vbool32_t mlt;
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 1000000000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 100000000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 10000000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 1000000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 100000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 10000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 1000u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 100u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);
        mlt = __riscv_vmsltu_vx_u32m1_b32(mag, 10u, vl);
        vdigits = __riscv_vsub_vx_i32m1_m(mlt, vdigits, 1, vl);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(va, 3, vl);
        vbool32_t mdiv3 = __riscv_vmseq_vx_i32m1_b32(vrem3, 0, vl);

        vint32m1_t state_new = __riscv_vsub_vv_i32m1(vs, vdigits, vl);
        vint32m1_t twod = __riscv_vadd_vv_i32m1(vdigits, vdigits, vl);
        state_new = __riscv_vadd_vv_i32m1_m(mdiv3, state_new, twod, vl);

        __riscv_vsse32_v_i32m1(sp, byte_stride, state_new, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t contrib = __riscv_vsub_vv_i32m1(vzero, vdigits, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(state_new, 0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t dminus1 = __riscv_vadd_vx_i32m1(vdigits, -1, vl);
        vint32m1_t posval = __riscv_vadd_vv_i32m1_m(mpos, vone, dminus1, vl);
        vint32m1_t cdiff = __riscv_vsub_vv_i32m1(posval, contrib, vl);
        contrib = __riscv_vadd_vv_i32m1_m(mdiv3, contrib, cdiff, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vl);

        i += (int)vl;
    }

    int acc_buf[vlmax];
    __riscv_vse32_v_i32m1(acc_buf, vacc, vlmax);
    long long total = 0;
    for (size_t j = 0; j < vlmax; ++j) {
        total += (long long)acc_buf[j];
    }

    return (int)total;
}
