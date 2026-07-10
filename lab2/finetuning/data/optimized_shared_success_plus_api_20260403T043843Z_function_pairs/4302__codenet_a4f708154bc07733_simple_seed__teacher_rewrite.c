/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4302
 * Dataset record id: teacher::codenet_a4f708154bc07733_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4f708154bc07733_simple_seed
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
int simple_seed_score(const int *S, int C, int R, int bit) {
    int cnt = 0;
    for (int j = 0; j < C; ++j) {
        int nb = bit ^ S[j];
        int tmp = 0;
        for (int i = 0; i < R; ++i) {
            if ((unsigned)nb & (1u << i)) {
                ++tmp;
            }
        }
        cnt += (tmp > (R - tmp)) ? tmp : (R - tmp);
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_score(const int *S, int C, int R, int bit)
{
    if (C <= 0) return 0;

    int Rbits = R;
    if (Rbits < 0) Rbits = 0;
    if (Rbits > 32) Rbits = 32;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < C;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));

        vuint32m1_t vS = __riscv_vle32_v_u32m1((const uint32_t *)(S + j), vl);
        vuint32m1_t vnb = __riscv_vxor_vx_u32m1(vS, (uint32_t)bit, vl);

        vint32m1_t vtmp = __riscv_vmv_v_x_i32m1(0, vl);
        for (int i = 0; i < Rbits; ++i) {
            uint32_t bitmask = (uint32_t)1u << (uint32_t)i;
            vuint32m1_t b = __riscv_vand_vx_u32m1(vnb, bitmask, vl);
            vbool32_t m = __riscv_vmsne_vx_u32m1_b32(b, 0, vl);
            vtmp = __riscv_vadd_vx_i32m1_m(m, vtmp, 1, vl);
        }

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vR, vtmp, vl);
        vint32m1_t vbest = __riscv_vmax_vv_i32m1(vtmp, vother, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vbest, vl);
        j += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, red, (size_t)1);
    return (int)out;
}
