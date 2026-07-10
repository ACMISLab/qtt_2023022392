/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3363
 * Dataset record id: teacher::codenet_80178559ff8ace6a_variant_a::grounded_direct_v1
 * sample_id: codenet_80178559ff8ace6a_variant_a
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
int stride_signed_prefix(const int *input, int length, int stride, int *output, int output_cap, unsigned long long *abs_reduction)
{
    if (input == 0 || output == 0 || abs_reduction == 0 || length <= 0 || stride <= 0 || output_cap <= 0) {
        return 0;
    }

    unsigned long long total = 0;
    int running = 0;
    int written = 0;

    for (int i = 0; i < length && written < output_cap; i += stride) {
        long long v = (long long)input[i];
        unsigned int mag = (unsigned int)(v < 0 ? -v : v);
        total += (unsigned long long)mag;

        int step = (int)(mag % 10u);
        if (v < 0) {
            running -= step;
        } else {
            running += step;
        }

        if (running < 0) {
            running = -running;
        }

        if (written > 0 && running < output[written - 1]) {
            output[written] = output[written - 1];
        } else {
            output[written] = running;
        }
        written++;
    }

    *abs_reduction = total;
    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_signed_prefix(const int *input, int length, int stride, int *output, int output_cap, unsigned long long *abs_reduction)
{
    if (input == 0 || output == 0 || abs_reduction == 0 || length <= 0 || stride <= 0 || output_cap <= 0) {
        return 0;
    }

    long long count_ll = ((long long)length + (long long)stride - 1) / (long long)stride;
    if (count_ll > (long long)output_cap) {
        count_ll = (long long)output_cap;
    }
    int count = (int)count_ll;
    long byte_stride = (long)stride * (long)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    for (int idx = 0; idx < count;) {
        size_t avl = (size_t)(count - idx);
        size_t vl = __riscv_vsetvl_e32m1(avl);

        vint32m1_t vin = __riscv_vlse32_v_i32m1((const int32_t *)(input + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, vl);
        vint32m1_t sign = __riscv_vsra_vx_i32m1(vin, 31, vl);
        vint32m1_t abs32 = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vin, sign, vl), sign, vl);
        vuint32m1_t mag32 = __riscv_vreinterpret_v_i32m1_u32m1(abs32);
        vint64m2_t mag64 = __riscv_vreinterpret_v_u64m2_i64m2(__riscv_vwaddu_vx_u64m2(mag32, 0, vl));
        vacc = __riscv_vadd_vv_i64m2(vacc, mag64, vl);

        idx += (int)vl;
    }

    vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    *abs_reduction = (unsigned long long)__riscv_vmv_x_s_i64m1_i64(red);

    int running = 0;
    int last_out = 0;
    const int *in_ptr = input;
    for (int written = 0; written < count; ++written) {
        long long v = (long long)*in_ptr;
        unsigned int mag = (unsigned int)(v < 0 ? -v : v);

        int step = (int)(mag % 10u);
        if (v < 0) {
            running -= step;
        } else {
            running += step;
        }
        if (running < 0) {
            running = -running;
        }

        if (written > 0 && running < last_out) {
            output[written] = last_out;
        } else {
            output[written] = running;
            last_out = running;
        }

        in_ptr += stride;
    }

    return count;
}
