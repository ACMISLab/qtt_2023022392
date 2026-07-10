/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6172
 * Dataset record id: teacher::codenet_9e018c8597ba8765_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9e018c8597ba8765_simple_seed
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
int search(int x, int y, int c, const int (*restrict maze)[5]) {
    int cnt = 0;
    while (x < 5 && maze[y][x] == c) {
        ++x;
        ++cnt;
    }
    return (cnt >= 3) ? cnt : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(int x, int y, int c, const int (*restrict maze)[5])
{
    if (x >= 5) return 0;

    const int32_t *p = (const int32_t *)&maze[y][x];
    size_t vl = __riscv_vsetvl_e32m1((size_t)(5 - x));

    vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
    vbool32_t mmis = __riscv_vmsne_vx_i32m1_b32(v, c, vl);
    long first_mis = __riscv_vfirst_m_b32(mmis, vl);

    int cnt = (first_mis < 0) ? (int)vl : (int)first_mis;
    return (cnt >= 3) ? cnt : 0;
}
