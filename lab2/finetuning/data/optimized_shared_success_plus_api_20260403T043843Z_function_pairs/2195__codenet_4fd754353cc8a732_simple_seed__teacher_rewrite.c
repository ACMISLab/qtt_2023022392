/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2195
 * Dataset record id: teacher::codenet_4fd754353cc8a732_simple_seed::grounded_direct_v1
 * sample_id: codenet_4fd754353cc8a732_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int dfs2_step(int s, const int *restrict a, int n, const int *restrict dfs2_vals, int *restrict memo2, int inf) {
    int res = inf;
    for (int i = n - 1; i >= 0; --i) {
        int ai = a[i];
        int t = s - ai;
        int valid = (t >= 0) && (ai & 1);
        int cand = valid ? (dfs2_vals[t] + 1) : res;
        res = (cand < res) ? cand : res;
    }
    memo2[s] = res;
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs2_step(int s,
              const int *restrict a,
              int n,
              const int *restrict dfs2_vals,
              int *restrict memo2,
              int inf)
{
    int res = inf;

    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1((int32_t)inf, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);

            vint32m1_t vneg = __riscv_vmul_vx_i32m1(va, -1, vl);
            vint32m1_t vt = __riscv_vadd_vx_i32m1(vneg, (int32_t)s, vl);

            vbool32_t m_tge0 = __riscv_vmsge_vx_i32m1_b32(vt, 0, vl);
            vint32m1_t vand1 = __riscv_vand_vx_i32m1(va, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);
            vbool32_t m_valid = __riscv_vmand_mm_b32(m_tge0, m_odd, vl);

            vuint32m1_t idx_u = __riscv_vreinterpret_v_i32m1_u32m1(vt);
            vuint32m1_t off = __riscv_vsll_vx_u32m1(idx_u, 2, vl);

            vint32m1_t vdp = __riscv_vluxei32_v_i32m1_m(m_valid, (const int32_t *)dfs2_vals, off, vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vdp, 1, vl);
            vmin_acc = __riscv_vmin_vv_i32m1_m(m_valid, vmin_acc, vcand, vl);

            i += (int)vl;
        }

        vlmax = __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t init = __riscv_vmv_v_x_i32m1((int32_t)inf, vlmax);
        vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, init, vlmax);
        int32_t out = (int32_t)inf;
        __riscv_vse32_v_i32m1(&out, red, 1);
        res = (int)out;
    }

    memo2[s] = res;
    return res;
}
