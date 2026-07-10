/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2402
 * Dataset record id: teacher::codenet_5728b854bd2159fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_5728b854bd2159fd_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void simple_construct_dp(const int *construct, int construct_size, int dp[16][16]) {
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            dp[i][j] = 0;
        }
    }
    for (int i = 0; i < construct_size; i++) {
        int v = construct[i] & 15;
        dp[v][v] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_construct_dp(const int *construct, int construct_size, int dp[16][16])
{
    int32_t *dp_flat = (int32_t *)&dp[0][0];
    size_t remaining = 256;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp_flat, z, vl);
        dp_flat += vl;
        remaining -= vl;
    }

    uint32_t seen = 0;
    if (construct_size > 0) {
        int i = 0;
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);
        while (i < construct_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(construct_size - i));
            vint32m1_t x_i = __riscv_vle32_v_i32m1((const int32_t *)(construct + i), vl);
            vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(x_i);
            vuint32m1_t v = __riscv_vand_vx_u32m1(x, 15u, vl);
            vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1u, vl);
            vuint32m1_t vbits = __riscv_vsll_vv_u32m1(vone, v, vl);
            vacc = __riscv_vor_vv_u32m1_tu(vacc, vacc, vbits, vl);
            i += (int)vl;
        }

        vuint32m1_t vred_init = __riscv_vmv_v_x_u32m1(0u, vlmax);
        vuint32m1_t vred = __riscv_vredor_vs_u32m1_u32m1(vacc, vred_init, vlmax);
        __riscv_vse32_v_u32m1(&seen, vred, 1);
    }

    for (int v = 0; v < 16; v++) {
        if (seen & ((uint32_t)1u << (uint32_t)v)) {
            dp[v][v] = 1;
        }
    }
}
