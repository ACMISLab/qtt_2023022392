/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3539
 * Dataset record id: teacher::codenet_87d038854e4279e9_variant_a::grounded_direct_v1
 * sample_id: codenet_87d038854e4279e9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int reduce_strided_windows(const int *input, const int *weights, int *state, int length, int window, int stride, int mod, int trigger) {
    int updated = 0;
    if (!input || !weights || !state) return 0;
    if (length <= 0 || window <= 0 || stride <= 0 || mod <= 1 || window > length) return 0;

    for (int start = 0, out_idx = 0; start + window <= length; start += stride, ++out_idx) {
        const int *seg = input + start;
        long long acc = 0;

        for (int j = 0; j < window; ++j) {
            int a = seg[j] % mod;
            int w = weights[(j * stride) % window] % mod;
            if (a < 0) a += mod;
            if (w < 0) w += mod;

            if ((j & 1) == 0) {
                acc += (long long)a * w;
            } else if (a > w) {
                acc += (long long)(a - w);
            } else {
                acc -= (long long)(w - a);
            }
        }

        int reduced = (int)(acc % mod);
        if (reduced < 0) reduced += mod;

        int cur = state[out_idx] % mod;
        if (cur < 0) cur += mod;

        if (reduced >= trigger) {
            state[out_idx] = reduced;
            ++updated;
        } else {
            state[out_idx] = (cur + reduced) % mod;
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_windows(const int *input, const int *weights, int *state, int length, int window, int stride, int mod, int trigger)
{
    int updated = 0;
    if (!input || !weights || !state) return 0;
    if (length <= 0 || window <= 0 || stride <= 0 || mod <= 1 || window > length) return 0;

    int wnorm[window];
    for (int j = 0; j < window; ++j) {
        int w = weights[(j * stride) % window] % mod;
        if (w < 0) w += mod;
        wnorm[j] = w;
    }

    for (int start = 0, out_idx = 0; start + window <= length; start += stride, ++out_idx) {
        const int *seg = input + start;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)window);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int j = 0; j < window; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(window - j));
            vint32m1_t vin = __riscv_vle32_v_i32m1(seg + j, vl);
            vint32m1_t vw = __riscv_vle32_v_i32m1(wnorm + j, vl);

            vint32m1_t va = __riscv_vrem_vx_i32m1(vin, mod, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(va, 0, vl);
            va = __riscv_vmerge_vvm_i32m1(va, __riscv_vadd_vx_i32m1(va, mod, vl), mneg, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
            vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(vidx, 1u, vl), 0u, vl);

            vint64m2_t va64 = __riscv_vsext_vf2_i64m2(va, vl);
            vint64m2_t vw64 = __riscv_vsext_vf2_i64m2(vw, vl);

            vint64m2_t vprod = __riscv_vmul_vv_i64m2(va64, vw64, vl);
            vint64m2_t vdiff = __riscv_vsub_vv_i64m2(va64, vw64, vl);
            vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vdiff, vprod, meven, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vl);

            j += (int)vl;
        }

        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
        long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

        int reduced = (int)(acc % mod);
        if (reduced < 0) reduced += mod;

        int cur = state[out_idx] % mod;
        if (cur < 0) cur += mod;

        if (reduced >= trigger) {
            state[out_idx] = reduced;
            ++updated;
        } else {
            state[out_idx] = (cur + reduced) % mod;
        }
    }

    return updated;
}
