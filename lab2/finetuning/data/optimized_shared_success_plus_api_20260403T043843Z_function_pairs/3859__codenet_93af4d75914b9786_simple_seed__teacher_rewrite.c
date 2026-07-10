/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3859
 * Dataset record id: teacher::codenet_93af4d75914b9786_simple_seed::grounded_direct_v1
 * sample_id: codenet_93af4d75914b9786_simple_seed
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
int score_and_clear_runs4(int H, int (*restrict x)[5], int score) {
    for (int j = 0; j < H; ++j) {
        for (int k = 0; k < 2; ++k) {
            int v = x[j][k];
            if (v == x[j][k + 1] && v == x[j][k + 2] && v == x[j][k + 3] && v >= 1) {
                score += v * 4;
                x[j][k] = 0;
                x[j][k + 1] = 0;
                x[j][k + 2] = 0;
                x[j][k + 3] = 0;
            }
        }
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_and_clear_runs4(int H, int (*restrict x)[5], int score)
{
    for (int j = 0; j < H; ++j) {
        for (int k = 0; k < 2; ++k) {
            const int v = x[j][k];
            if (v < 1) {
                continue;
            }

            const int32_t *base = (const int32_t *)(const void *)&x[j][k];
            const size_t vl = __riscv_vsetvl_e32m1(4);
            const vint32m1_t vec = __riscv_vle32_v_i32m1(base, vl);

            const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vec, v, vl);
            if (__riscv_vcpop_m_b32(meq, vl) == vl) {
                score += v * 4;
                const vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(void *)base, z, vl);
            }
        }
    }

    return score;
}
