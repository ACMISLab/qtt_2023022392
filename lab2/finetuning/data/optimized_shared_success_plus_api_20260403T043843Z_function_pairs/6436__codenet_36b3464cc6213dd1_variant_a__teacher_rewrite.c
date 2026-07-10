/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6436
 * Dataset record id: teacher::codenet_36b3464cc6213dd1_variant_a::spill_safe_v1
 * sample_id: codenet_36b3464cc6213dd1_variant_a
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
int filter_stride_accumulate(const int *input, int n, int stride, int threshold, int *state, long long *sum_out)
{
    int kept = 0;
    if (!input || !state || !sum_out || n <= 0 || stride <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        state[i] = 1;
    }

    for (int base = 2; base * base < n; ++base) {
        if (state[base] == 0) {
            continue;
        }
        for (int j = base * base; j < n; j += base) {
            int v = input[j * stride];
            if (v < threshold) {
                state[j] = 0;
            }
        }
    }

    long long acc = 0;
    for (int i = 0; i < n; ++i) {
        int v = input[i * stride];
        if (state[i] && v >= threshold) {
            acc += (long long)v;
            ++kept;
        } else if (!state[i] && v > threshold + (i & 1)) {
            state[i] = 1;
            acc += (long long)(v - threshold);
            ++kept;
        }
    }

    *sum_out = acc;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_stride_accumulate(const int *input, int n, int stride, int threshold, int *state, long long *sum_out)
{
    int kept = 0;
    if (!input || !state || !sum_out || n <= 0 || stride <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(state + i), ones, vl);
        i += (int)vl;
    }

    for (int base = 2; base * base < n; ++base) {
        if (state[base] == 0) {
            continue;
        }
        for (int j = base * base; j < n; j += base) {
            int v = input[(ptrdiff_t)j * (ptrdiff_t)stride];
            if (v < threshold) {
                state[j] = 0;
            }
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    const vint64m1_t vzero64_1 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = vzero64;
    vint32m1_t vkept = vzero32;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vlse32_v_i32m1((const int32_t *)(input + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);
        vint32m1_t vst = __riscv_vle32_v_i32m1((const int32_t *)(state + i), vl);

        vbool32_t m_state = __riscv_vmsne_vx_i32m1_b32(vst, 0, vl);
        vbool32_t m_ge_thr = __riscv_vmsge_vx_i32m1_b32(vin, threshold, vl);
        vbool32_t m1 = __riscv_vmand_mm_b32(m_state, m_ge_thr, vl);

        vbool32_t m_state0 = __riscv_vmnot_m_b32(m_state, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vpar_u = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vint32m1_t vpar = __riscv_vreinterpret_v_u32m1_i32m1(vpar_u);
        vint32m1_t vthp = __riscv_vadd_vx_i32m1(vpar, threshold, vl);
        vbool32_t m_gt_thp = __riscv_vmslt_vv_i32m1_b32(vthp, vin, vl);
        vbool32_t m2 = __riscv_vmand_mm_b32(m_state0, m_gt_thp, vl);

        vint64m2_t vin64 = __riscv_vwadd_vx_i64m2(vin, 0, vl);
        vint64m2_t vin64_m1 = __riscv_vmerge_vvm_i64m2(vzero64, vin64, m1, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vin64_m1, vl);

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vin, threshold, vl);
        vint64m2_t vdiff64 = __riscv_vwadd_vx_i64m2(vdiff, 0, vl);
        vint64m2_t vdiff64_m2 = __riscv_vmerge_vvm_i64m2(vzero64, vdiff64, m2, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vdiff64_m2, vl);

        vint32m1_t vdelta1 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m1, vl);
        vint32m1_t vdelta2 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m2, vl);
        vkept = __riscv_vadd_vv_i32m1(vkept, vdelta1, vl);
        vkept = __riscv_vadd_vv_i32m1(vkept, vdelta2, vl);

        vst = __riscv_vmerge_vxm_i32m1(vst, 1, m2, vl);
        __riscv_vse32_v_i32m1((int32_t *)(state + i), vst, vl);

        i += (int)vl;
    }

    vint64m1_t vacc1 = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64_1, vlmax);
    long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vacc1);
    vint32m1_t vkept1 = __riscv_vredsum_vs_i32m1_i32m1(vkept, vzero32, vlmax);
    kept = (int)__riscv_vmv_x_s_i32m1_i32(vkept1);
    *sum_out = acc;
    return kept;
}
