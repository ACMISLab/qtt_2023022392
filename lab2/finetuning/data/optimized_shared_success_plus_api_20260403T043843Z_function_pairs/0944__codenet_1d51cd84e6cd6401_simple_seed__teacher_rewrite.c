/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0944
 * Dataset record id: teacher::codenet_1d51cd84e6cd6401_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d51cd84e6cd6401_simple_seed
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
void solve(int R, int M, int *restrict dp1, int *restrict dp2, int *restrict T) {
    for (int i = 1; i < R; ++i) {
        dp1[i] = R;
        dp2[i] = R;
    }
    for (int i = 1; i <= M + 1; ++i) {
        T[i - 1] = (i * (i + 1) * (i + 2)) / 6;
    }
    for (int i = 0; i < M; ++i) {
        int t = T[i];
        (void)t;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int R, int M, int *restrict dp1, int *restrict dp2, int *restrict T)
{
    if (R > 1) {
        size_t remaining = (size_t)(R - 1);
        int32_t *p1 = (int32_t *)dp1 + 1;
        int32_t *p2 = (int32_t *)dp2 + 1;
        const int32_t r32 = (int32_t)R;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vR = __riscv_vmv_v_x_i32m1(r32, vl);
            __riscv_vse32_v_i32m1(p1, vR, vl);
            __riscv_vse32_v_i32m1(p2, vR, vl);
            p1 += vl;
            p2 += vl;
            remaining -= vl;
        }
    }

    int nT = M + 1;
    for (int idx = 0; idx < nT; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nT - idx));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (uint32_t)(idx + 1), vl);
        vuint32m1_t vi1 = __riscv_vadd_vx_u32m1(vi, 1u, vl);
        vuint32m1_t vi2 = __riscv_vadd_vx_u32m1(vi, 2u, vl);
        vuint32m1_t prod = __riscv_vmul_vv_u32m1(vi, vi1, vl);
        prod = __riscv_vmul_vv_u32m1(prod, vi2, vl);
        vuint32m1_t vres = __riscv_vdivu_vx_u32m1(prod, 6u, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(T + idx), vres, vl);
        idx += (int)vl;
    }
}
