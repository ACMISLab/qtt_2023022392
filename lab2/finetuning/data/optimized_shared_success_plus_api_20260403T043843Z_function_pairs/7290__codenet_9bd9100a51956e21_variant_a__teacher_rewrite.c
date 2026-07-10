/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7290
 * Dataset record id: teacher::codenet_9bd9100a51956e21_variant_a::grounded_direct_v1
 * sample_id: codenet_9bd9100a51956e21_variant_a
 * split: test
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int adjust_and_reduce_strided(int *arr, int length, int stride, int limit) {
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int total = 0;
    while (i < length) {
        int idx = i * stride;
        long long value = (long long)arr[idx];
        if (value < 0) {
            value = -value;
        }

        int digit_sum = 0;
        while (value > 0) {
            digit_sum += (int)(value % 10);
            value /= 10;
        }

        if (digit_sum >= limit) {
            arr[idx] -= digit_sum;
        } else {
            arr[idx] += (limit - digit_sum);
        }

        total += arr[idx];
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int adjust_and_reduce_strided(int *arr, int length, int stride, int limit)
{
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int vlmax_i = (int)vlmax;

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    int i = 0;

    if (vlmax_i > 0) {
        for (; i + vlmax_i <= length; i += vlmax_i) {
            size_t vl = vlmax;
            vint32m1_t vx = __riscv_vlse32_v_i32m1(
                (const int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);

            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vx, 31, vl);
            vint32m1_t vabs_s = __riscv_vxor_vv_i32m1(vx, vsign, vl);
            vabs_s = __riscv_vsub_vv_i32m1(vabs_s, vsign, vl);
            vuint32m1_t vtmp = __riscv_vreinterpret_v_i32m1_u32m1(vabs_s);
            vuint32m1_t vdsum = __riscv_vmv_v_x_u32m1(0, vl);

            for (int it = 0; it < 10; ++it) {
                vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vtmp, 10U, vl);
                vdsum = __riscv_vadd_vv_u32m1(vdsum, vrem, vl);
                vtmp = __riscv_vdivu_vx_u32m1(vtmp, 10U, vl);
            }

            vint32m1_t vdig = __riscv_vreinterpret_v_u32m1_i32m1(vdsum);
            vint32m1_t vlimit = __riscv_vmv_v_x_i32m1(limit, vl);
            vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vdig, limit, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vlimit, vdig, vl);
            vint32m1_t vsubd = __riscv_vsub_vv_i32m1(vx, vdig, vl);
            vint32m1_t vaddd = __riscv_vadd_vv_i32m1(vx, vdiff, vl);
            vint32m1_t vupd = __riscv_vmerge_vvm_i32m1(vaddd, vsubd, mge, vl);

            __riscv_vsse32_v_i32m1((int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vupd, vl);

            vint64m2_t vupd64 = __riscv_vsext_vf2_i64m2(vupd, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vupd64, vl);
        }
    }

    long long tail_total = 0;
    for (; i < length; ++i) {
        int idx = i * stride;
        long long value = (long long)arr[idx];
        if (value < 0) {
            value = -value;
        }

        int digit_sum = 0;
        while (value > 0) {
            digit_sum += (int)(value % 10);
            value /= 10;
        }

        if (digit_sum >= limit) {
            arr[idx] -= digit_sum;
        } else {
            arr[idx] += (limit - digit_sum);
        }

        tail_total += (long long)arr[idx];
    }

    size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    long long vec_total = 0;
    __riscv_vse64_v_i64m1((int64_t *)&vec_total, vred, vl1);

    return (int)(vec_total + tail_total);
}
