/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2316
 * Dataset record id: teacher::codenet_53fab4288e99d7c4_simple_seed::grounded_direct_v1
 * sample_id: codenet_53fab4288e99d7c4_simple_seed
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
int calc(const int *restrict board, int h, int w, int ground) {
    int count = 0;
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        count += (board[i] == ground);
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(const int *restrict board, int h, int w, int ground)
{
    int n = h * w;
    if (n <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcount = vzero;

    size_t i = 0;
    while (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n - i);

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(board + i), vl);
        vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)ground, vl);

        vint32m1_t ones_or_zero = __riscv_vmerge_vxm_i32m1(vzero, 1, eq, vl);
        vcount = __riscv_vadd_vv_i32m1(vcount, ones_or_zero, vl);
        i += vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
