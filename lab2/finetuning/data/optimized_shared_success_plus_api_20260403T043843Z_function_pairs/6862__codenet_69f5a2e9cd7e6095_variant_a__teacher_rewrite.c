/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6862
 * Dataset record id: teacher::codenet_69f5a2e9cd7e6095_variant_a::grounded_direct_v1
 * sample_id: codenet_69f5a2e9cd7e6095_variant_a
 * split: val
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
int decayed_window_update(const int *input, int *output, int length, int stride, int bias)
{
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int global_sum = 0;
    for (int i = 0; i < length; ++i) {
        int local = 0;
        int weight = 10;
        for (int step = 0, idx = i; step < 10 && idx >= 0; ++step, idx -= stride) {
            local += input[idx] * weight;
            --weight;
        }

        if (local > bias) {
            output[i] = local - bias;
        } else if (local < -bias) {
            output[i] = local + bias;
        } else {
            output[i] = 0;
        }

        global_sum += output[i];
    }

    return global_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decayed_window_update(const int *input, int *output, int length, int stride, int bias)
{
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int global_sum = 0;
    int i = 0;
    int warmup = 9 * stride;
    if (warmup > length) {
        warmup = length;
    }

    for (; i < warmup; ++i) {
        int local = 0;
        int weight = 10;
        for (int step = 0, idx = i; step < 10 && idx >= 0; ++step, idx -= stride) {
            local += input[idx] * weight;
            --weight;
        }

        if (local > bias) {
            output[i] = local - bias;
        } else if (local < -bias) {
            output[i] = local + bias;
        } else {
            output[i] = 0;
        }

        global_sum += output[i];
    }

    int have_vec = 0;
    size_t vl_acc = 0;
    vint32m1_t vgsum;

    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        if (!have_vec) {
            have_vec = 1;
            vl_acc = vl;
            vgsum = __riscv_vmv_v_x_i32m1(0, vl_acc);
        }

        vint32m1_t vlocal = __riscv_vmv_v_x_i32m1(0, vl);
        for (int step = 0; step < 10; ++step) {
            const int *base = input + (i - step * stride);
            vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)base, vl);
            int w = 10 - step;
            vint32m1_t vprod = __riscv_vmul_vx_i32m1(vin, w, vl);
            vlocal = __riscv_vadd_vv_i32m1(vlocal, vprod, vl);
        }

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vlocal, bias, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vlocal, -bias, vl);
        vint32m1_t vpos = __riscv_vsub_vx_i32m1(vlocal, bias, vl);
        vint32m1_t vneg = __riscv_vadd_vx_i32m1(vlocal, bias, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vpos, m_gt, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vneg, m_lt, vl);

        __riscv_vse32_v_i32m1((int32_t *)(output + i), vout, vl);
        vgsum = __riscv_vadd_vv_i32m1(vgsum, vout, vl);

        i += (int)vl;
    }

    if (have_vec) {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vgsum, vzero, vl_acc);
        global_sum += __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return global_sum;
}
