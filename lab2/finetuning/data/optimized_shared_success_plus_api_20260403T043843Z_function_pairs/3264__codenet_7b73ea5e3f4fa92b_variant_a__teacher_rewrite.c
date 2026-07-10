/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3264
 * Dataset record id: teacher::codenet_7b73ea5e3f4fa92b_variant_a::grounded_direct_v1
 * sample_id: codenet_7b73ea5e3f4fa92b_variant_a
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
int propagate_strided_reduction(const int *src, int n, int max_hops, int stride, int cap, int *state)
{
    if (src == 0 || state == 0 || n <= 0 || max_hops <= 0 || stride <= 0) {
        return 0;
    }

    if (cap < 0) {
        cap = 0;
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        int acc = src[i];

        for (int hop = 1; hop <= max_hops; ++hop) {
            int prev = i - hop * stride;
            if (prev < 0) {
                break;
            }
            acc += state[prev];
        }

        if (acc > cap) {
            acc = cap;
        } else if ((i & 1) != 0 && acc < 0) {
            acc = 0;
        }

        state[i] = acc;
        total += acc;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_strided_reduction(const int *src, int n, int max_hops, int stride, int cap, int *state)
{
    if (src == 0 || state == 0 || n <= 0 || max_hops <= 0 || stride <= 0) {
        return 0;
    }

    if (cap < 0) {
        cap = 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    int base = 0;
    for (int k = 0; base < n; ++k, base += stride) {
        int block_len = stride;
        if (block_len > n - base) {
            block_len = n - base;
        }

        int hmax = k;
        if (hmax > max_hops) {
            hmax = max_hops;
        }

        for (int j = 0; j < block_len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(block_len - j));
            int idx = base + j;

            vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(src + idx), vl);
            for (int hop = 1; hop <= hmax; ++hop) {
                const int *prevp = state + (idx - hop * stride);
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)prevp, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vprev, vl);
            }

            vacc = __riscv_vmin_vx_i32m1(vacc, cap, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx, vl);
            vuint32m1_t voddbit = __riscv_vand_vx_u32m1(vindex, 1u, vl);
            vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(voddbit, 0u, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vacc, 0, vl);
            vbool32_t mzero = __riscv_vmand_mm_b32(modd, mneg, vl);
            vacc = __riscv_vsub_vv_i32m1_m(mzero, vacc, vacc, vl);

            __riscv_vse32_v_i32m1((int32_t *)(state + idx), vacc, vl);
            vtotal = __riscv_vadd_vv_i32m1_tu(vtotal, vtotal, vacc, vl);
            j += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
