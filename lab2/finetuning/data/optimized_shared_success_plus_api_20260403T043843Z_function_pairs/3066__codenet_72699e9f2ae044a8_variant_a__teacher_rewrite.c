/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3066
 * Dataset record id: teacher::codenet_72699e9f2ae044a8_variant_a::grounded_direct_v1
 * sample_id: codenet_72699e9f2ae044a8_variant_a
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
int selective_sieve_reduce(int *state, const int *values, int n, int stride, int min_value) {
    if (state == 0 || values == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        state[i] = (values[i] >= min_value) ? 1 : 0;
    }

    for (int base = 2; base <= n / base; ++base) {
        if (state[base] == 0) {
            continue;
        }

        int multiple = base + base;
        int hop = 0;
        while (multiple < n) {
            if ((hop & 1) == 0) {
                state[multiple] = 0;
            }
            multiple += base;
            ++hop;
        }
    }

    int sum = 0;
    for (int i = 0; i < n; i += stride) {
        if (*(state + i)) {
            sum += *(values + i);
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int selective_sieve_reduce(int *state, const int *values, int n, int stride, int min_value)
{
    if (state == 0 || values == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    if (min_value == (-2147483647 - 1)) {
        for (; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(state + i), ones, vl);
            i += (int)vl;
        }
    } else {
        int threshold = min_value - 1;
        for (; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
            vbool32_t ge_mask = __riscv_vmsgt_vx_i32m1_b32(vv, threshold, vl);
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t out = __riscv_vmerge_vxm_i32m1(zeros, 1, ge_mask, vl);
            __riscv_vse32_v_i32m1((int32_t *)(state + i), out, vl);
            i += (int)vl;
        }
    }

    for (int base = 2; base <= n / base; ++base) {
        if (state[base] == 0) {
            continue;
        }

        int multiple = base + base;
        int hop = 0;
        while (multiple < n) {
            if ((hop & 1) == 0) {
                state[multiple] = 0;
            }
            multiple += base;
            ++hop;
        }
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    int idx = 0;
    for (; idx + (int)vlmax <= count; idx += (int)vlmax) {
        const int32_t *sp = (const int32_t *)(state + idx * stride);
        const int32_t *vp = (const int32_t *)(values + idx * stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(sp, byte_stride, vlmax);
        vint32m1_t vv = __riscv_vlse32_v_i32m1(vp, byte_stride, vlmax);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vv, vs, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);

    for (; idx < count; ++idx) {
        int pos = idx * stride;
        if (state[pos]) {
            sum += values[pos];
        }
    }

    return sum;
}
