/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5922
 * Dataset record id: teacher::codenet_fc8a66ad8821402f_simple_seed::grounded_direct_v1
 * sample_id: codenet_fc8a66ad8821402f_simple_seed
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
void init(int M, int N, int *restrict dp, int *restrict dp1, int *restrict dp2) {
    dp[0] = 0;
    dp1[0] = 0;
    dp2[0] = 0;

    for (int i = 1; i < M; ++i) {
        dp[i] = i * (i + 1) * (i + 2) / 6;
    }

    for (int i = 1; i < N; ++i) {
        dp1[i] = N;
        dp2[i] = N;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int M, int N, int *restrict dp, int *restrict dp1, int *restrict dp2)
{
    dp[0] = 0;
    dp1[0] = 0;
    dp2[0] = 0;

    for (int i = 1; i < M; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(M - i));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vi1 = __riscv_vadd_vx_u32m1(vi, 1u, vl);
        vuint32m1_t vi2 = __riscv_vadd_vx_u32m1(vi, 2u, vl);
        vuint32m1_t prod = __riscv_vmul_vv_u32m1(vi, vi1, vl);
        prod = __riscv_vmul_vv_u32m1(prod, vi2, vl);
        vuint32m1_t res = __riscv_vdivu_vx_u32m1(prod, 6u, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(dp + i), res, vl);
        i += (int)vl;
    }

    for (int i = 1; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        vint32m1_t vN = __riscv_vmv_v_x_i32m1((int32_t)N, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp1 + i), vN, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp2 + i), vN, vl);
        i += (int)vl;
    }
}
