/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5490
 * Dataset record id: teacher::codenet_da16a7964e18a1a2_simple_seed::grounded_direct_v1
 * sample_id: codenet_da16a7964e18a1a2_simple_seed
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
int flush_chain_points(int *restrict stone_line, int chain, int point) {
    if (chain > 1) {
        for (; chain >= 0; --chain) {
            point += stone_line[4 - chain];
            stone_line[4 - chain] = 0;
        }
        return point;
    } else {
        return point;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int flush_chain_points(int *restrict stone_line, int chain, int point)
{
    if (chain > 1) {
        size_t n = (size_t)chain + 1u;
        int32_t *base = (int32_t *)(stone_line + (4 - chain));

        size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        for (size_t i = 0; i < n; i += vlmax) {
            size_t remaining = n - i;
            if (remaining >= vlmax) {
                vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                __riscv_vse32_v_i32m1(base + i, vzero, vlmax);
            } else {
                vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)remaining, vlmax);
                vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(base + i), vlmax);
                vacc = __riscv_vadd_vv_i32m1_m(m, vacc, v, vlmax);
                __riscv_vse32_v_i32m1_m(m, base + i, vzero, vlmax);
            }
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        point += __riscv_vmv_x_s_i32m1_i32(vred);
    }
    return point;
}
