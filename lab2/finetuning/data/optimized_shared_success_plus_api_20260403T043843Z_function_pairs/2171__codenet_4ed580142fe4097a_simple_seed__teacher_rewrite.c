/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2171
 * Dataset record id: teacher::codenet_4ed580142fe4097a_simple_seed::grounded_direct_v1
 * sample_id: codenet_4ed580142fe4097a_simple_seed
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
void relax10_from_source(int s, const int *d, int *cost) {
    unsigned int used = 0u;
    int mi = s;
    for (int i = 0; i < 10; ++i) {
        int next = mi;
        int best = 200000000;
        used |= 1u << mi;
        for (int j = 0; j < 10; ++j) {
            if ((used & (1u << j)) == 0u) {
                int cand = cost[mi] + d[mi * 10 + j];
                if (cand < cost[j]) {
                    cost[j] = cand;
                }
                if (cost[j] < best) {
                    best = cost[j];
                    next = j;
                }
            }
        }
        mi = next;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax10_from_source(int s, const int *d, int *cost)
{
    unsigned int used = 0u;
    int mi = s;

    for (int i = 0; i < 10; ++i) {
        used |= 1u << (unsigned int)mi;

        int32_t base_cost = (int32_t)cost[mi];
        const int32_t *row = (const int32_t *)(d + mi * 10);

        size_t vl = __riscv_vsetvl_e32m1(10);
        vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)cost, vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1(row, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vd, base_cost, vl);

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1u, vl);
        vuint32m1_t vbit = __riscv_vsll_vv_u32m1(vone, vidx, vl);
        vuint32m1_t vused = __riscv_vand_vx_u32m1(vbit, (uint32_t)used, vl);
        vbool32_t m_not_used = __riscv_vmseq_vx_u32m1_b32(vused, 0u, vl);

        vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vcand, vcost, vl);
        vbool32_t m_upd = __riscv_vmand_mm_b32(m_not_used, m_lt, vl);
        __riscv_vse32_v_i32m1_m(m_upd, (int32_t *)cost, vcand, vl);

        int next = mi;
        int best = 200000000;
        for (int j = 0; j < 10; ++j) {
            if ((used & (1u << (unsigned int)j)) == 0u) {
                int cj = cost[j];
                if (cj < best) {
                    best = cj;
                    next = j;
                }
            }
        }

        mi = next;
    }
}
