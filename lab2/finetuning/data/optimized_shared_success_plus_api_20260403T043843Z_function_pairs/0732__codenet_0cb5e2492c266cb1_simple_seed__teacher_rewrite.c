/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0732
 * Dataset record id: teacher::codenet_0cb5e2492c266cb1_simple_seed::grounded_direct_v1
 * sample_id: codenet_0cb5e2492c266cb1_simple_seed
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
void init_memo(int memo[100][21]) {
    for (int i = 0; i < 100; i++) {
        for (int j = 0; j < 21; j++) {
            memo[i][j] = -1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_memo(int memo[100][21])
{
    int32_t *p = (int32_t *)(void *)&memo[0][0];
    size_t n = (size_t)100u * 21u;
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(p + i, v, vl);
        i += vl;
    }
}
