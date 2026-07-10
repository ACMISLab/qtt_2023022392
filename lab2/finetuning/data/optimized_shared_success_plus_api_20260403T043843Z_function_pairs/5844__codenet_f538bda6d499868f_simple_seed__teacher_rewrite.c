/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5844
 * Dataset record id: teacher::codenet_f538bda6d499868f_simple_seed::grounded_direct_v1
 * sample_id: codenet_f538bda6d499868f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void update_min_steps(int *dp, int i, const int *vals, int vals_len) {
    for (int j = 0; j < vals_len; ++j) {
        int idx = i - vals[j];
        if (idx >= 0) {
            int cand = dp[idx] + 1;
            dp[i] = cand < dp[i] ? cand : dp[i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_min_steps(int *dp, int i, const int *vals, int vals_len)
{
    int cur = dp[i];
    if (vals_len <= 0) {
        return;
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)vals_len);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vint32m1_t vi = __riscv_vmv_v_x_i32m1((int32_t)i, vl);

    vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1((int32_t)cur, vl);

    for (int j = 0; j < vals_len; j += (int)vl) {
        const int rem = vals_len - j;
        const vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

        const vint32m1_t vvals =
            __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(vals + j), vl);

        const vint32m1_t vidx = __riscv_vsub_vv_i32m1(vi, vvals, vl);
        const vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vidx, 0, vl);
        const vbool32_t m_valid = __riscv_vmand_mm_b32(m_in, m_ge0, vl);

        const vuint32m1_t idx_u = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
        const vuint32m1_t off = __riscv_vsll_vx_u32m1(idx_u, 2, vl);

        const vint32m1_t vdp =
            __riscv_vluxei32_v_i32m1_m(m_valid, (const int32_t *)dp, off, vl);
        const vint32m1_t vcand = __riscv_vadd_vx_i32m1(vdp, 1, vl);

        vmin_acc = __riscv_vmin_vv_i32m1_m(m_valid, vmin_acc, vcand, vl);
    }

    const vint32m1_t vres = __riscv_vredmin_vs_i32m1_i32m1(
        vmin_acc, __riscv_vmv_v_x_i32m1((int32_t)cur, vl), vl);

    int32_t out = (int32_t)cur;
    __riscv_vse32_v_i32m1(&out, vres, 1);
    dp[i] = (int)out;
}
