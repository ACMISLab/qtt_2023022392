/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6742
 * Dataset record id: teacher::codenet_3824152e536651c2_simple_seed::grounded_direct_v1
 * sample_id: codenet_3824152e536651c2_simple_seed
 * split: val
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
void init(int *dp, int m){
    for (int i = 0; i < m; ++i) {
        dp[i] = (i * (i + 1) * (i + 2)) / 6;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *dp, int m)
{
    #include <stddef.h>
    #include <stdint.h>
    #include <riscv_vector.h>

    if (m <= 0) return;

    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));

        vuint32m1_t vk = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vk_m1 = __riscv_vadd_vx_u32m1(vk, (uint32_t)-1, vl);
        vuint32m1_t vk_m2 = __riscv_vadd_vx_u32m1(vk, (uint32_t)-2, vl);

        vuint32m1_t vc2 = __riscv_vmul_vv_u32m1(vk, vk_m1, vl);
        vc2 = __riscv_vsrl_vx_u32m1(vc2, 1, vl);

        vuint32m1_t vc3 = __riscv_vmul_vv_u32m1(vc2, vk_m2, vl);
        vc3 = __riscv_vdivu_vx_u32m1(vc3, 3u, vl);

        int64_t ii = (int64_t)i;
        int64_t a2 = ii + 2;
        int64_t a1 = ((ii + 2) * (ii + 1)) / 2;
        int64_t a0 = (ii * (ii + 1) * (ii + 2)) / 6;

        vuint32m1_t v = __riscv_vmv_v_x_u32m1((uint32_t)a0, vl);

        vuint32m1_t t1 = __riscv_vmul_vx_u32m1(vk, (uint32_t)a1, vl);
        v = __riscv_vadd_vv_u32m1(v, t1, vl);

        vuint32m1_t t2 = __riscv_vmul_vx_u32m1(vc2, (uint32_t)a2, vl);
        v = __riscv_vadd_vv_u32m1(v, t2, vl);

        v = __riscv_vadd_vv_u32m1(v, vc3, vl);

        __riscv_vse32_v_u32m1((uint32_t *)dp + i, v, vl);
        i += (int)vl;
    }
}
