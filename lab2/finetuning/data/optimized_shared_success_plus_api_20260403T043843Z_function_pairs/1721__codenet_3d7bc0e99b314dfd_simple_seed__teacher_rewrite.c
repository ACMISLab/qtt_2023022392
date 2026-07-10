/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1721
 * Dataset record id: teacher::codenet_3d7bc0e99b314dfd_simple_seed::grounded_direct_v1
 * sample_id: codenet_3d7bc0e99b314dfd_simple_seed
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
void prime(int *num, int n) {
    for (int i = 0; i < n; ++i) {
        num[i] = (i > 1) && ((i & 1) != 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime(int *num, int n)
{
    if (n <= 0) {
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        vuint32m1_t odd01 = __riscv_vand_vx_u32m1(idx, 1u, vl);
        vbool32_t m_gt1 = __riscv_vmsgtu_vx_u32m1_b32(idx, 1u, vl);

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t gt1_ones = __riscv_vmerge_vxm_u32m1(vzero, 1u, m_gt1, vl);
        vuint32m1_t out = __riscv_vand_vv_u32m1(odd01, gt1_ones, vl);

        __riscv_vse32_v_u32m1((uint32_t *)(num + i), out, vl);
        i += (int)vl;
    }
}
