/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4538
 * Dataset record id: teacher::codenet_af429d9fa3980e79_simple_seed::grounded_direct_v1
 * sample_id: codenet_af429d9fa3980e79_simple_seed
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
void init(int *p, int lim) {
    for (int i = 0; i < lim; ++i) {
        int ge2 = i > 1;
        int is2 = i == 2;
        int odd = i & 1;
        p[i] = ge2 & (is2 | odd);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *p, int lim)
{
    for (int i = 0; i < lim; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lim - i));

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vidx = __riscv_vadd_vx_u32m1(vidx, (unsigned int)i, vl);

        vbool32_t m_ge2 = __riscv_vmsgtu_vx_u32m1_b32(vidx, 1u, vl);
        vbool32_t m_is2 = __riscv_vmseq_vx_u32m1_b32(vidx, 2u, vl);

        vuint32m1_t odd = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vuint32m1_t tmp = __riscv_vmerge_vxm_u32m1(odd, 1u, m_is2, vl);

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
        vuint32m1_t ge2 = __riscv_vmerge_vxm_u32m1(vzero, 1u, m_ge2, vl);

        vuint32m1_t out = __riscv_vand_vv_u32m1(ge2, tmp, vl);
        __riscv_vse32_v_u32m1((unsigned int *)(p + i), out, vl);

        i += (int)vl;
    }
}
