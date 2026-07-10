/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2403
 * Dataset record id: teacher::codenet_572ee21b68e4ec37_simple_seed::grounded_direct_v1
 * sample_id: codenet_572ee21b68e4ec37_simple_seed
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
void clear_bombs_and_fall(const int bomb[restrict static 5][5],
                          int fie[restrict static 5][5],
                          void (*fall)(int)) {
    for (int j = 0; j < 5; ++j) {
        for (int i = 0; i < 5; ++i) {
            fie[j][i] = (bomb[j][i] == 1) ? 0 : fie[j][i];
        }
    }
    for (int i = 0; i < 5; ++i) {
        fall(i);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_bombs_and_fall(const int bomb[restrict static 5][5], int fie[restrict static 5][5], void (*fall)(int))
{
    const int32_t *b = (const int32_t *)&bomb[0][0];
    int32_t *f = (int32_t *)&fie[0][0];
    size_t idx = 0;
    while (idx < 25u) {
        size_t vl = __riscv_vsetvl_e32m1(25u - idx);
        vint32m1_t vb = __riscv_vle32_v_i32m1(b + idx, vl);
        vint32m1_t vf = __riscv_vle32_v_i32m1(f + idx, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vb, 1, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(vf, 0, m, vl);
        __riscv_vse32_v_i32m1(f + idx, out, vl);
        idx += vl;
    }

    for (int i = 0; i < 5; ++i) {
        fall(i);
    }
}
