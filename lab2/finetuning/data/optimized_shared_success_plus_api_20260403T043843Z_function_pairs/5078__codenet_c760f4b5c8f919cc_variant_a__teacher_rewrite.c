/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5078
 * Dataset record id: teacher::codenet_c760f4b5c8f919cc_variant_a::grounded_direct_v1
 * sample_id: codenet_c760f4b5c8f919cc_variant_a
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
int build_strided_profile(const int *b, int cnt1, const int *c, int cnt2, int step, int out[]) {
    int i;
    int violations = 0;
    int reduction = 0;

    if (step < 1) {
        step = 1;
    }
    if (cnt1 <= 0 || cnt2 <= 0) {
        return 0;
    }

    out[0] = b[0] - c[0];

    for (i = 1; i < cnt1; ++i) {
        int cur = b[i];
        int prev = b[i - 1];
        if (cur < prev) {
            int drop = prev - cur;
            violations += drop;
            out[i] = out[i - 1] - drop;
        } else {
            out[i] = out[i - 1] + (cur - prev);
        }
    }

    for (i = 0; i < cnt2; i += step) {
        int idx = i % cnt1;
        int diff = c[i] - b[idx];

        if (diff > 0) {
            out[idx] += diff;
        } else {
            out[idx] -= (-diff) / 2;
        }

        reduction += out[idx];
    }

    return reduction - violations;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_profile(const int *b, int cnt1, const int *c, int cnt2, int step, int out[])
{
    int violations = 0;
    int reduction = 0;

    if (step < 1) step = 1;
    if (cnt1 <= 0 || cnt2 <= 0) return 0;

    const int c0 = c[0];

    for (int k = 0; k < cnt1; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt1 - k));
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + k), vl);
        vint32m1_t vo = __riscv_vsub_vx_i32m1(vb, c0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + k), vo, vl);
        k += (int)vl;
    }

    if (cnt1 > 1) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 1; i < cnt1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt1 - i));
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(b + i - 1), vl);
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(b + i), vl);
            vbool32_t mdrop = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vprev, vcur, vl);
            vbool32_t mzero = __riscv_vmnot_m_b32(mdrop, vl);
            vint32m1_t vdrop = __riscv_vmerge_vxm_i32m1(vdiff, 0, mzero, vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vdrop, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t out_viols;
        __riscv_vse32_v_i32m1(&out_viols, vsum, 1);
        violations = (int)out_viols;
    }

    for (int i = 0; i < cnt2; i += step) {
        int idx = i % cnt1;
        int diff = c[i] - b[idx];

        if (diff > 0) {
            out[idx] += diff;
        } else {
            out[idx] -= (-diff) / 2;
        }

        reduction += out[idx];
    }

    return reduction - violations;
}
