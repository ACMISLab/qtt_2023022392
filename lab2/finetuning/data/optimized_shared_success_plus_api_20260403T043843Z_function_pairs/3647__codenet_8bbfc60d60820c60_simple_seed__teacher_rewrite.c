/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3647
 * Dataset record id: teacher::codenet_8bbfc60d60820c60_simple_seed::grounded_direct_v1
 * sample_id: codenet_8bbfc60d60820c60_simple_seed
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
void relax_spfa_simple(int s, int m, const int *dis, int *d, int *vis) {
    d[s] = 0;
    vis[s] = 1;
    int active = 1;

    while (active) {
        active = 0;
        for (int index = 0; index <= m; ++index) {
            if (!vis[index]) {
                continue;
            }
            vis[index] = 0;
            for (int i = 0; i <= m; ++i) {
                int nd = d[index] + dis[index * (m + 1) + i];
                if (d[i] > nd) {
                    d[i] = nd;
                    if (!vis[i]) {
                        vis[i] = 1;
                        active = 1;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_spfa_simple(int s, int m, const int *dis, int *d, int *vis)
{
    d[s] = 0;
    vis[s] = 1;
    int active = 1;

    const int n = m + 1;

    while (active) {
        active = 0;

        for (int index = 0; index < n; ++index) {
            if (!vis[index]) {
                continue;
            }
            vis[index] = 0;

            const int base = d[index];
            const int *dis_row = dis + index * n;

            int i = 0;
            while (i < n) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

                const vint32m1_t vdis =
                    __riscv_vle32_v_i32m1((const int32_t *)(dis_row + i), vl);
                const vint32m1_t vnd = __riscv_vadd_vx_i32m1(vdis, (int32_t)base, vl);

                const vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
                const vint32m1_t vnewd = __riscv_vmin_vv_i32m1(vd, vnd, vl);
                const vbool32_t m_update = __riscv_vmsne_vv_i32m1_b32(vnewd, vd, vl);
                __riscv_vse32_v_i32m1((int32_t *)(d + i), vnewd, vl);

                const vint32m1_t vvis =
                    __riscv_vle32_v_i32m1((const int32_t *)(vis + i), vl);
                const vbool32_t m_vis0 = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
                const vbool32_t m_new = __riscv_vmand_mm_b32(m_update, m_vis0, vl);

                const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vse32_v_i32m1_m(m_new, (int32_t *)(vis + i), vone, vl);

                if (!active && __riscv_vcpop_m_b32(m_new, vl)) {
                    active = 1;
                }

                i += (int)vl;
            }
        }
    }
}
