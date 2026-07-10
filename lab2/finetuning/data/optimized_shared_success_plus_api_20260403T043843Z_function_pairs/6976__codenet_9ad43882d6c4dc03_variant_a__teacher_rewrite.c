/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6976
 * Dataset record id: teacher::codenet_9ad43882d6c4dc03_variant_a::grounded_direct_v1
 * sample_id: codenet_9ad43882d6c4dc03_variant_a
 * split: val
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
int collect_rising_steps(const int *samples, int n, int stride, int min_step,
                         int *tmp_stack, int stack_cap, int *out_steps, int *out_sum) {
    if (!samples || !tmp_stack || !out_steps || !out_sum || n <= 1 || stack_cap <= 0) {
        if (out_sum) {
            *out_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int i = stride;
    int prev = samples[0];
    int top = -1;
    int sum = 0;

    while (i < n && top + 1 < stack_cap) {
        int cur = samples[i];
        int step = cur - prev;
        if (step >= min_step) {
            top++;
            tmp_stack[top] = step;
            sum += step;
        }
        prev = cur;
        i += stride;
    }

    int j = 0;
    while (top >= 0) {
        out_steps[j] = tmp_stack[top];
        j++;
        top--;
    }

    *out_sum = sum;
    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_rising_steps(const int *samples, int n, int stride, int min_step, int *tmp_stack, int stack_cap, int *out_steps, int *out_sum)
{
    if (!samples || !tmp_stack || !out_steps || !out_sum || n <= 1 || stack_cap <= 0) {
        if (out_sum) {
            *out_sum = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int idx = stride;
    int prev = samples[0];
    int top = -1;
    long stride_bytes = (long)stride * (long)sizeof(int);

    while (idx < n && top + 1 < stack_cap) {
        int remaining = (n - idx + stride - 1) / stride;
        int cap_remaining = stack_cap - (top + 1);
        if (remaining > cap_remaining) {
            remaining = cap_remaining;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vcur = __riscv_vlse32_v_i32m1(samples + idx, stride_bytes, vl);
        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vcur, prev, vl);
        vint32m1_t vstep = __riscv_vsub_vv_i32m1(vcur, vprev, vl);

        vbool32_t m = __riscv_vmsge_vx_i32m1_b32(vstep, min_step, vl);
        size_t cnt = __riscv_vcpop_m_b32(m, vl);

        if (cnt) {
            vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vstep, m, vl);
            size_t vl_store = __riscv_vsetvl_e32m1(cnt);
            __riscv_vse32_v_i32m1(tmp_stack + (top + 1), vpack, vl_store);
            top += (int)cnt;
        }

        prev = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vcur, vl - 1, vl));
        idx += (int)((int)vl * stride);
    }

    int sum = 0;
    if (top >= 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int k = top + 1;
        int pos = 0;
        while (pos < k) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - pos));
            vint32m1_t v = __riscv_vle32_v_i32m1(tmp_stack + pos, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(v, vl), vl);
            pos += (int)vl;
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        sum = (int)__riscv_vmv_x_s_i64m1_i64(red);
    }

    int j = 0;
    while (top >= 0) {
        out_steps[j++] = tmp_stack[top--];
    }

    *out_sum = sum;
    return j;
}
