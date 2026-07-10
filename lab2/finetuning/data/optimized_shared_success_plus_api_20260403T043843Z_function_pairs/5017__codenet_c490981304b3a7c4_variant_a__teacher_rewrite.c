/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5017
 * Dataset record id: teacher::codenet_c490981304b3a7c4_variant_a::grounded_direct_v1
 * sample_id: codenet_c490981304b3a7c4_variant_a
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
int accumulate_strided_deltas(const int *input, int n, int stride, int *acc, int acc_len)
{
    if (input == 0 || acc == 0 || n <= 1 || stride <= 0 || acc_len <= 0) {
        return 0;
    }

    for (int i = 0; i < acc_len; ++i) {
        acc[i] = 0;
    }

    int positive_sum = 0;

    for (int base = 0; base < stride && base < n; ++base) {
        int lane_step = 0;
        for (int i = base + stride; i < n; i += stride) {
            int delta = input[i] - input[i - stride];
            int idx = (base + lane_step) % acc_len;
            int *slot = acc + idx;

            if (delta > 0) {
                *slot += delta;
                positive_sum += delta;
            } else {
                *slot += (-delta) / 2;
            }

            if (*slot > 1000000) {
                *slot = 1000000;
            }

            ++lane_step;
        }
    }

    for (int i = 1; i < acc_len; ++i) {
        if (acc[i] < acc[i - 1] / 2) {
            acc[i] += acc[i - 1] / 4;
        }
    }

    return positive_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_deltas(const int *input, int n, int stride, int *acc, int acc_len)
{
    if (input == 0 || acc == 0 || n <= 1 || stride <= 0 || acc_len <= 0) {
        return 0;
    }

    for (int i = 0; i < acc_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(acc_len - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(acc + i, vzero, vl);
        i += (int)vl;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum_pos = __riscv_vmv_v_x_i32m1(0, vlmax);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int base = 0; base < stride && base < n; ++base) {
        int lane_step = 0;
        int i = base + stride;

        while (i < n) {
            int remaining = ((n - 1 - i) / stride) + 1;
            int idx = (base + lane_step) % acc_len;
            int room = acc_len - idx;
            int chunk = remaining < room ? remaining : room;
            size_t vl = __riscv_vsetvl_e32m1((size_t)chunk);

            const int *curr_ptr = input + i;
            const int *prev_ptr = curr_ptr - stride;

            vint32m1_t vcurr =
                __riscv_vlse32_v_i32m1((const int32_t *)curr_ptr, byte_stride, vl);
            vint32m1_t vprev =
                __riscv_vlse32_v_i32m1((const int32_t *)prev_ptr, byte_stride, vl);

            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vcurr, vprev, vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vdelta, 0, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vdelta, vzero, mpos, vl);
            vsum_pos = __riscv_vadd_vv_i32m1(vsum_pos, vpos, vl);

            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdelta, vl);
            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vneg, 1, vl);
            vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vdelta, vhalf, mpos, vl);

            vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(acc + idx), vl);
            vint32m1_t vout = __riscv_vadd_vv_i32m1(vacc, vadd, vl);
            vout = __riscv_vmin_vx_i32m1(vout, 1000000, vl);
            __riscv_vse32_v_i32m1((int32_t *)(acc + idx), vout, vl);

            lane_step += (int)vl;
            i += (int)vl * stride;
        }
    }

    for (int i = 1; i < acc_len; ++i) {
        if (acc[i] < acc[i - 1] / 2) {
            acc[i] += acc[i - 1] / 4;
        }
    }

    int32_t reduce_buf[1];
    vint32m1_t vzero_red = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum_pos, vzero_red, vlmax);
    __riscv_vse32_v_i32m1(reduce_buf, vred, 1);
    return reduce_buf[0];
}
