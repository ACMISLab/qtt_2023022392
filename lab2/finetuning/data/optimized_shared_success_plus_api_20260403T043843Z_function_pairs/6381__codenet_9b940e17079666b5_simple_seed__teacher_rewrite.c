/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6381
 * Dataset record id: teacher::codenet_9b940e17079666b5_simple_seed::skeleton_first_v1
 * sample_id: codenet_9b940e17079666b5_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int score_cookie_columns_with_flips(const int *cookie, int r, int c, unsigned int flip_mask) {
    int result = 0;
    int col;
    for (col = 0; col < c; ++col) {
        int ones = 0;
        int row;
        for (row = 0; row < r; ++row) {
            int bit = (cookie[row * c + col] != 0);
            bit ^= (int)((flip_mask >> row) & 1U);
            ones += bit;
        }
        result += (ones > (r - ones)) ? ones : (r - ones);
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_cookie_columns_with_flips(const int *cookie, int r, int c, unsigned int flip_mask) {
    int result = 0;

    for (int col = 0; col < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - col));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int row = 0; row < r; ++row) {
            int flip = (int)((flip_mask >> row) & 1U);
            int base = row * c + col;
            const int32_t *rowp = (const int32_t *)(cookie + base);
            vint32m1_t vc = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vc, 0, vl);
            vint32m1_t vbits = __riscv_vmerge_vxm_i32m1(vzero, 1, mnz, vl);
            if (flip) {
                vbits = __riscv_vxor_vx_i32m1(vbits, 1, vl);
            }
            vone = __riscv_vadd_vv_i32m1(vone, vbits, vl);
        }

        vint32m1_t vzeros = __riscv_vrsub_vx_i32m1(vone, r, vl);
        vint32m1_t vmaxv = __riscv_vmax_vv_i32m1(vone, vzeros, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vmaxv, vzero, vl);
        result += __riscv_vmv_x_s_i32m1_i32(vsum);

        col += (int)vl;
    }

    return result;
}
