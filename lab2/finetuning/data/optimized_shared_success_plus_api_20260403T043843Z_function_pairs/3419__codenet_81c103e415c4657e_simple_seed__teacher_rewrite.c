/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3419
 * Dataset record id: teacher::codenet_81c103e415c4657e_simple_seed::grounded_direct_v1
 * sample_id: codenet_81c103e415c4657e_simple_seed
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
int bfs(int H, int W, int *times, int inf, int hp, int N) {
    int i;
    int total = H * W;

    for (i = 0; i < total; ++i) {
        times[i] = inf;
    }

    while (hp <= N) {
        ++hp;
    }

    return hp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int H, int W, int *times, int inf, int hp, int N)
{
    int total = H * W;

    if (total > 0) {
        size_t n = (size_t)total;
        size_t idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - idx);
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
            __riscv_vse32_v_i32m1((int32_t *)(times + idx), vfill, vl);
            idx += vl;
        }
    }

    while (hp <= N) {
        ++hp;
    }

    return hp;
}
