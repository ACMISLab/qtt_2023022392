/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3874
 * Dataset record id: teacher::codenet_943479ed9a7f57e8_simple_seed::grounded_direct_v1
 * sample_id: codenet_943479ed9a7f57e8_simple_seed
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
int solve(const int *arr, int n, int E) {
    int ans = 1000000;
    for (int i = 0; i < n; ++i) {
        int x = E - arr[i];
        int cand = x + i;
        int better = (x >= 0) && (cand < ans);
        ans = better ? cand : ans;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *arr, int n, int E)
{
    const int ans_init = 1000000;
    if (n <= 0) {
        return ans_init;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    if (vlmax == 0) {
        int ans = ans_init;
        for (int i = 0; i < n; ++i) {
            int x = E - arr[i];
            int cand = x + i;
            int better = (x >= 0) && (cand < ans);
            ans = better ? cand : ans;
        }
        return ans;
    }

    const vuint32m1_t vid_u32 = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u32);
    const vint32m1_t vE = __riscv_vmv_v_x_i32m1((int32_t)E, vlmax);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1((int32_t)ans_init, vlmax);

    size_t i = 0;
    while (i < (size_t)n) {
        const size_t remaining = (size_t)n - i;
        const vbool32_t m_range = __riscv_vmsltu_vx_u32m1_b32(vid_u32, (uint32_t)remaining, vlmax);

        const vint32m1_t va = __riscv_vle32_v_i32m1_m(m_range, (const int32_t *)(arr + i), vlmax);
        const vint32m1_t vx = __riscv_vsub_vv_i32m1(vE, va, vlmax);
        const vbool32_t m_nonneg = __riscv_vmsge_vx_i32m1_b32(vx, 0, vlmax);
        const vbool32_t m_use = __riscv_vmand_mm_b32(m_range, m_nonneg, vlmax);

        vint32m1_t vidx = __riscv_vadd_vx_i32m1(vid, (int32_t)i, vlmax);
        const vint32m1_t vcand = __riscv_vadd_vv_i32m1(vx, vidx, vlmax);

        vmin = __riscv_vmin_vv_i32m1_m(m_use, vmin, vcand, vlmax);
        i += vlmax;
    }

    const vint32m1_t vred_init = __riscv_vmv_v_x_i32m1((int32_t)ans_init, vlmax);
    const vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vred_init, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
