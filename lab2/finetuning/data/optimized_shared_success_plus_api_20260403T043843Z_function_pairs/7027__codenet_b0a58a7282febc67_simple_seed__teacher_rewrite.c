/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7027
 * Dataset record id: teacher::codenet_b0a58a7282febc67_simple_seed::grounded_direct_v1
 * sample_id: codenet_b0a58a7282febc67_simple_seed
 * split: val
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
int solve(const int *restrict tx, const int *restrict ty, int s) {
    int maximum = 0;
    for (int i = 1; i < s; ++i) {
        for (int j = i; j < s; ++j) {
            int matched = (tx[i] + tx[j] == s);
            int candidate = ty[i] + ty[j];
            maximum = (matched && candidate > maximum) ? candidate : maximum;
        }
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *restrict tx, const int *restrict ty, int s)
{
    int maximum = 0;
    if (s <= 1) return 0;

    for (int i = 1; i < s; ++i) {
        int32_t txi = (int32_t)tx[i];
        int32_t tyi = (int32_t)ty[i];

        size_t vlmax = __riscv_vsetvl_e32m8((size_t)-1);
        vint32m8_t vmaxv = __riscv_vmv_v_x_i32m8(0, vlmax);

        for (int j = i; j < s; ) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(s - j));

            vint32m8_t vtx = __riscv_vle32_v_i32m8((const int32_t *)(tx + j), vl);
            vint32m8_t vty = __riscv_vle32_v_i32m8((const int32_t *)(ty + j), vl);

            vint32m8_t vsumtx = __riscv_vadd_vx_i32m8(vtx, txi, vl);
            vbool4_t matched = __riscv_vmseq_vx_i32m8_b4(vsumtx, (int32_t)s, vl);
            vint32m8_t vcand = __riscv_vadd_vx_i32m8(vty, tyi, vl);

            vmaxv = __riscv_vmax_vv_i32m8_m(matched, vmaxv, vcand, vl);

            j += (int)vl;
        }

        size_t vl = __riscv_vsetvl_e32m8((size_t)-1);
        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, (size_t)1);
        vint32m1_t vred = __riscv_vredmax_vs_i32m8_i32m1(vmaxv, vinit, vl);
        int32_t best;
        __riscv_vse32_v_i32m1(&best, vred, (size_t)1);
        if ((int)best > maximum) maximum = (int)best;
    }

    return maximum;
}
