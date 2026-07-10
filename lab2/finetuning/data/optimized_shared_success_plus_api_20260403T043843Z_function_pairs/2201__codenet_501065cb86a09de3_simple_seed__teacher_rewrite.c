/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2201
 * Dataset record id: teacher::codenet_501065cb86a09de3_simple_seed::grounded_direct_v1
 * sample_id: codenet_501065cb86a09de3_simple_seed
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
void simple_seed(int n, int *list, int *dp1, int *dp2) {
    for (int i = 0; i < n; ++i) {
        int k = i + 1;
        int t = (int)(((long long)k * (k + 1) * (k + 2)) / 6);
        list[i] = t;
        dp1[i] = t;
        dp2[i] = t & 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int n, int *list, int *dp1, int *dp2)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        int k0 = i + 1;
        int64_t kk = (int64_t)k0;

        int32_t t0 = (int32_t)((kk * (kk + 1) * (kk + 2)) / 6);
        int32_t dt0 = (int32_t)(((kk + 1) * (kk + 2)) / 2);
        int32_t ddt0 = (int32_t)(k0 + 2);

        vuint32m1_t vj = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vjm1 = __riscv_vsub_vx_u32m1(vj, 1, vl);
        vuint32m1_t vjm2 = __riscv_vsub_vx_u32m1(vj, 2, vl);

        vuint32m1_t vc2 = __riscv_vmul_vv_u32m1(vj, vjm1, vl);
        vc2 = __riscv_vsrl_vx_u32m1(vc2, 1, vl);

        vuint32m1_t vc3 = __riscv_vmul_vv_u32m1(vc2, vjm2, vl);
        vc3 = __riscv_vdivu_vx_u32m1(vc3, 3, vl);

        vuint32m1_t vt = __riscv_vmv_v_x_u32m1((uint32_t)t0, vl);
        vt = __riscv_vadd_vv_u32m1(vt, __riscv_vmul_vx_u32m1(vj, (uint32_t)dt0, vl), vl);
        vt = __riscv_vadd_vv_u32m1(vt, __riscv_vmul_vx_u32m1(vc2, (uint32_t)ddt0, vl), vl);
        vt = __riscv_vadd_vv_u32m1(vt, vc3, vl);

        __riscv_vse32_v_u32m1((uint32_t *)list + i, vt, vl);
        __riscv_vse32_v_u32m1((uint32_t *)dp1 + i, vt, vl);
        __riscv_vse32_v_u32m1((uint32_t *)dp2 + i, __riscv_vand_vx_u32m1(vt, 1u, vl), vl);

        i += (int)vl;
    }
}
