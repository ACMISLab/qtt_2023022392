/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1796
 * Dataset record id: teacher::codenet_4064511d1cf279d0_simple_seed::grounded_direct_v1
 * sample_id: codenet_4064511d1cf279d0_simple_seed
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
void settetra(int *restrict tetra, int *restrict tri, int tetra_size) {
    if (tetra_size <= 0) {
        return;
    }
    tetra[0] = 0;
    tri[0] = 0;
    for (int i = 1; i < tetra_size; ++i) {
        tri[i] = tri[i - 1] + i;
        tetra[i] = tetra[i - 1] + tri[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void settetra(int *restrict tetra, int *restrict tri, int tetra_size)
{
    if (tetra_size <= 0) {
        return;
    }

    tetra[0] = 0;
    tri[0] = 0;

    int i = 1;
    uint32_t tri_prev = 0;
    uint32_t tetra_prev = 0;

    while (i < tetra_size) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(tetra_size - i));

        vuint32m1_t vk = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vkp1 = __riscv_vadd_vx_u32m1(vk, 1, vl);

        // D = k*(k+1)/2
        vuint32m1_t vD = __riscv_vmul_vv_u32m1(vk, vkp1, vl);
        vD = __riscv_vdivu_vx_u32m1(vD, 2, vl);

        vuint32m1_t vtri = __riscv_vmul_vx_u32m1(vkp1, (uint32_t)i, vl);
        vtri = __riscv_vadd_vv_u32m1(vtri, vD, vl);
        vtri = __riscv_vadd_vx_u32m1(vtri, tri_prev, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(tri + i), vtri, vl);

        // B = (k+1)*(k+2)/2, C = k*(k+1)*(k+2)/6
        vuint32m1_t vkp2 = __riscv_vadd_vx_u32m1(vk, 2, vl);

        vuint32m1_t vB = __riscv_vmul_vv_u32m1(vkp1, vkp2, vl);
        vB = __riscv_vdivu_vx_u32m1(vB, 2, vl);

        vuint32m1_t vC = __riscv_vmul_vv_u32m1(vk, vkp1, vl);
        vC = __riscv_vmul_vv_u32m1(vC, vkp2, vl);
        vC = __riscv_vdivu_vx_u32m1(vC, 6, vl);

        vuint32m1_t vt = __riscv_vmul_vx_u32m1(vkp1, tri_prev, vl);
        vuint32m1_t vterm2 = __riscv_vmul_vx_u32m1(vB, (uint32_t)i, vl);
        vt = __riscv_vadd_vv_u32m1(vt, vterm2, vl);
        vt = __riscv_vadd_vv_u32m1(vt, vC, vl);
        vt = __riscv_vadd_vx_u32m1(vt, tetra_prev, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(tetra + i), vt, vl);

        uint64_t vl_i = (uint64_t)vl;
        uint64_t tri_last64 = (uint64_t)tri_prev + (uint64_t)i * vl_i + ((vl_i - 1) * vl_i) / 2;
        uint64_t tetra_last64 = (uint64_t)tetra_prev
            + vl_i * (uint64_t)tri_prev
            + (uint64_t)i * (vl_i * (vl_i + 1) / 2)
            + ((vl_i - 1) * vl_i * (vl_i + 1) / 6);

        tri_prev = (uint32_t)tri_last64;
        tetra_prev = (uint32_t)tetra_last64;

        i += (int)vl;
    }
}
