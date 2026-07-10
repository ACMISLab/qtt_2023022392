/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3239
 * Dataset record id: teacher::codenet_7ab3073fe11691bd_simple_seed::grounded_direct_v1
 * sample_id: codenet_7ab3073fe11691bd_simple_seed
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
void fill_dp_from_construct(const int *construct, int construct_len, int dp[16][16]) {
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            dp[i][j] = 0;
        }
    }
    for (int i = 0; i < construct_len && i < 16; i++) {
        int v = construct[i];
        if (v >= 0 && v < 16) {
            dp[i][v] = 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_dp_from_construct(const int *construct, int construct_len, int dp[16][16])
{
    int32_t *dst = (int32_t *)&dp[0][0];
    size_t n = 16u * 16u;
    size_t off = 0;
    while (off < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - off);
        vint32m8_t z = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(dst + off, z, vl);
        off += vl;
    }

    int limit = construct_len;
    if (limit > 16) {
        limit = 16;
    }
    if (limit < 0) {
        limit = 0;
    }

    for (int i = 0; i < limit; i++) {
        int v = construct[i];
        if ((unsigned)v < 16u) {
            dp[i][v] = 1;
        }
    }
}
