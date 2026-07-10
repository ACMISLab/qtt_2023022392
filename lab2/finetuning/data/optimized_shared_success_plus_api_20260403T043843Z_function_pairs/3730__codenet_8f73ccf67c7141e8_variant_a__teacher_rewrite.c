/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3730
 * Dataset record id: teacher::codenet_8f73ccf67c7141e8_variant_a::grounded_direct_v1
 * sample_id: codenet_8f73ccf67c7141e8_variant_a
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
int analyze_stride_quads(const int *x, int n, int stride, int target, int *profile, int profile_len) {
    if (!x || !profile || n <= 0 || stride <= 0 || profile_len <= 0) {
        return 0;
    }

    for (int i = 0; i < profile_len; ++i) {
        profile[i] = 0;
    }

    int hits = 0;
    for (int base = 0; base + 3 * stride < n; ++base) {
        int q[4];
        int sum = 0;

        for (int k = 0; k < 4; ++k) {
            q[k] = x[base + k * stride];
            sum += q[k];
        }

        if (sum == target) {
            hits++;
        }

        int trend = (q[3] - q[0]) + ((q[2] >= q[1]) ? 1 : -1);
        int idx = trend % profile_len;
        if (idx < 0) {
            idx += profile_len;
        }

        if (sum >= target) {
            profile[idx] += 1;
        } else {
            profile[idx] -= 1;
        }
    }

    int bonus = 0;
    for (int i = 0; i < profile_len; ++i) {
        if (profile[i] > 0) {
            bonus += profile[i];
        }
    }

    return hits + bonus;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_stride_quads(const int *x, int n, int stride, int target, int *profile, int profile_len)
{
    if (!x || !profile || n <= 0 || stride <= 0 || profile_len <= 0) {
        return 0;
    }

    int pi = 0;
    while (pi < profile_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(profile_len - pi));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(profile + pi), vzero, vl);
        pi += (int)vl;
    }

    int hits = 0;
    for (int base = 0; base + 3 * stride < n; ++base) {
        int q0 = x[base];
        int q1 = x[base + stride];
        int q2 = x[base + 2 * stride];
        int q3 = x[base + 3 * stride];

        int sum = q0 + q1 + q2 + q3;
        if (sum == target) {
            hits++;
        }

        int trend = (q3 - q0) + ((q2 >= q1) ? 1 : -1);
        int idx = trend % profile_len;
        if (idx < 0) {
            idx += profile_len;
        }

        if (sum >= target) {
            profile[idx] += 1;
        } else {
            profile[idx] -= 1;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)profile_len);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int remaining = profile_len;
    const int32_t *pp = (const int32_t *)profile;
    while (remaining >= (int)vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(pp, vlmax);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero, v, m_pos, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vpos, vlmax);
        pp += (long)vlmax;
        remaining -= (int)vlmax;
    }

    int bonus_tail = 0;
    for (int i = 0; i < remaining; ++i) {
        int v = pp[i];
        if (v > 0) {
            bonus_tail += v;
        }
    }

    vint32m1_t vsum =
        __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int bonus = __riscv_vmv_x_s_i32m1_i32(vsum) + bonus_tail;

    return hits + bonus;
}
