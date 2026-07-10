/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5695
 * Dataset record id: teacher::codenet_e83cc175df478b68_simple_seed::grounded_direct_v1
 * sample_id: codenet_e83cc175df478b68_simple_seed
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
int count_open_right_down_edges(int n, int m, const int *mapKK) {
    int count = 0;
    for (int idx = 0; idx < n * m; ++idx) {
        int x = idx / m;
        int y = idx % m;
        if (mapKK[idx] == 1) {
            continue;
        }
        for (int i = 0; i < 2; ++i) {
            int qx = x + (i == 0);
            int qy = y + (i == 1);
            if ((qx < n) && (qy < m) && (mapKK[qx * m + qy] != 1)) {
                count++;
            }
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_open_right_down_edges(int n, int m, const int *mapKK)
{
    if (n <= 0 || m <= 0) {
        return 0;
    }

    const int32_t *map32 = (const int32_t *)(const void *)mapKK;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);

    if (m >= 2) {
        int inner = m - 1;
        for (int x = 0; x < n; ++x) {
            const int32_t *row = map32 + (size_t)x * (size_t)m;
            for (int y = 0; y < inner; y += (int)vlmax) {
                size_t remaining = (size_t)(inner - y);
                vbool32_t m_active =
                    __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

                vint32m1_t vcur = __riscv_vle32_v_i32m1_m(m_active, row + y, vlmax);
                vint32m1_t vnxt = __riscv_vle32_v_i32m1_m(m_active, row + y + 1, vlmax);
                vcur = __riscv_vmerge_vvm_i32m1(vone, vcur, m_active, vlmax);
                vnxt = __riscv_vmerge_vvm_i32m1(vone, vnxt, m_active, vlmax);

                vbool32_t m_open0 = __riscv_vmsne_vx_i32m1_b32(vcur, 1, vlmax);
                vbool32_t m_open1 = __riscv_vmsne_vx_i32m1_b32(vnxt, 1, vlmax);
                vbool32_t m_edge = __riscv_vmand_mm_b32(m_open0, m_open1, vlmax);
                vacc = __riscv_vadd_vx_u32m1_m(m_edge, vacc, 1u, vlmax);
            }
        }
    }

    if (n >= 2) {
        for (int x = 0; x < n - 1; ++x) {
            const int32_t *row0 = map32 + (size_t)x * (size_t)m;
            const int32_t *row1 = row0 + m;
            for (int y = 0; y < m; y += (int)vlmax) {
                size_t remaining = (size_t)(m - y);
                vbool32_t m_active =
                    __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

                vint32m1_t v0 = __riscv_vle32_v_i32m1_m(m_active, row0 + y, vlmax);
                vint32m1_t v1 = __riscv_vle32_v_i32m1_m(m_active, row1 + y, vlmax);
                v0 = __riscv_vmerge_vvm_i32m1(vone, v0, m_active, vlmax);
                v1 = __riscv_vmerge_vvm_i32m1(vone, v1, m_active, vlmax);

                vbool32_t m_open0 = __riscv_vmsne_vx_i32m1_b32(v0, 1, vlmax);
                vbool32_t m_open1 = __riscv_vmsne_vx_i32m1_b32(v1, 1, vlmax);
                vbool32_t m_edge = __riscv_vmand_mm_b32(m_open0, m_open1, vlmax);
                vacc = __riscv_vadd_vx_u32m1_m(m_edge, vacc, 1u, vlmax);
            }
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vinit, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
