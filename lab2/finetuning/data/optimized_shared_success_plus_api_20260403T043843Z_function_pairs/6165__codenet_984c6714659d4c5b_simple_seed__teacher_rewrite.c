/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6165
 * Dataset record id: teacher::codenet_984c6714659d4c5b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_984c6714659d4c5b_simple_seed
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
int finalize_maze_state(const char *maze, int *state, int h, int w, int end_r, int end_c) {
    int i = 0;
    int total = h * w;
    int end_idx = end_r * w + end_c;
    while (i < total) {
        if (maze[i] == 'X') {
            state[i] = -1;
        } else if (state[i] < 0) {
            state[i] = 0;
        }
        ++i;
    }
    return state[end_idx];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int finalize_maze_state(const char *maze, int *state, int h, int w, int end_r, int end_c)
{
    int i = 0;
    int total = h * w;
    int end_idx = end_r * w + end_c;

    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));

        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(state + i), vl);
        vuint8mf4_t vm = __riscv_vle8_v_u8mf4((const uint8_t *)(maze + i), vl);

        vbool32_t is_x = __riscv_vmseq_vx_u8mf4_b32(vm, (uint8_t)'X', vl);
        vbool32_t is_neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        vbool32_t neg_not_x = __riscv_vmandn_mm_b32(is_neg, is_x, vl);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vs, -1, is_x, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, 0, neg_not_x, vl);
        __riscv_vse32_v_i32m1((int32_t *)(state + i), vout, vl);

        i += (int)vl;
    }

    return state[end_idx];
}
