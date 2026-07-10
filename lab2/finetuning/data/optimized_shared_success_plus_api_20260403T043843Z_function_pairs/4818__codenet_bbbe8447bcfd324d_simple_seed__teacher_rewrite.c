/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4818
 * Dataset record id: teacher::codenet_bbbe8447bcfd324d_simple_seed::grounded_direct_v1
 * sample_id: codenet_bbbe8447bcfd324d_simple_seed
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
void simple_seed_dp(int max, int tetra_len, const int *restrict tetra, int *restrict dp0, int *restrict dp1) {
    dp0[0] = 0;
    dp1[0] = 0;
    for (int v = 0; v <= max; ++v) {
        for (int i = 0; i < tetra_len; ++i) {
            int t = tetra[i];
            int dst = v + t;
            if (dst <= max) {
                int cand0 = dp0[v] + 1;
                dp0[dst] = (dp0[dst] < cand0) ? dp0[dst] : cand0;

                int cand1 = dp1[v] + 1;
                int old1 = dp1[dst];
                int min1 = (old1 < cand1) ? old1 : cand1;
                dp1[dst] = (t % 2 != 0) ? min1 : old1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_dp(int max, int tetra_len, const int *restrict tetra, int *restrict dp0, int *restrict dp1)
{
    int32_t *dp032 = (int32_t *)dp0;
    int32_t *dp132 = (int32_t *)dp1;
    const int32_t *tetra32 = (const int32_t *)tetra;

    dp032[0] = 0;
    dp132[0] = 0;

    for (int v = 0; v <= max; ++v) {
        int32_t dp0v = dp032[v];
        int32_t dp1v = dp132[v];
        int32_t cand0 = dp0v + 1;
        int32_t cand1 = dp1v + 1;

        int i = 0;
        while (i < tetra_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(tetra_len - i));

            vint32m1_t vt = __riscv_vle32_v_i32m1(tetra32 + i, vl);
            vint32m1_t vdst = __riscv_vadd_vx_i32m1(vt, (int32_t)v, vl);

            vbool32_t m_in = __riscv_vmsle_vx_i32m1_b32(vdst, (int32_t)max, vl);
            vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vdst);
            vidx = __riscv_vmul_vx_u32m1(vidx, (uint32_t)sizeof(int32_t), vl);

            vint32m1_t vold0 = __riscv_vluxei32_v_i32m1_m(m_in, dp032, vidx, vl);
            vint32m1_t vnew0 = __riscv_vmin_vx_i32m1(vold0, cand0, vl);
            __riscv_vsuxei32_v_i32m1_m(m_in, dp032, vidx, vnew0, vl);

            vuint32m1_t vt_u = __riscv_vreinterpret_v_i32m1_u32m1(vt);
            vuint32m1_t vodd_bits = __riscv_vand_vx_u32m1(vt_u, 1u, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vodd_bits, 0u, vl);
            vbool32_t m1 = __riscv_vmand_mm_b32(m_in, m_odd, vl);

            vint32m1_t vold1 = __riscv_vluxei32_v_i32m1_m(m1, dp132, vidx, vl);
            vint32m1_t vnew1 = __riscv_vmin_vx_i32m1(vold1, cand1, vl);
            __riscv_vsuxei32_v_i32m1_m(m1, dp132, vidx, vnew1, vl);

            i += (int)vl;
        }
    }
}
