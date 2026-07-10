/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0761
 * Dataset record id: teacher::codenet_0e6f6abbda09e0d3_simple_seed::grounded_direct_v1
 * sample_id: codenet_0e6f6abbda09e0d3_simple_seed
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
int bfs(int H, int W, int N, const int *sx, const int *sy, int *times) {
    int i, j, hp = 0;
    int seeded = 0;
    const int inf = 0x3f3f3f3f;

    for (i = 0; i < H; ++i) {
        for (j = 0; j < W; ++j) {
            times[i * W + j] = inf;
        }
    }

    while (hp <= N) {
        int x = sx[hp];
        int y = sy[hp];
        if ((unsigned)x < (unsigned)H && (unsigned)y < (unsigned)W) {
            times[x * W + y] = 0;
            ++seeded;
        }
        ++hp;
    }

    return seeded;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int H, int W, int N, const int *sx, const int *sy, int *times)
{
    int hp = 0;
    int seeded = 0;
    const int inf = 0x3f3f3f3f;

    if (H > 0 && W > 0) {
        size_t n = (size_t)H * (size_t)W;
        size_t remaining = n;
        int32_t *p = (int32_t *)times;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
            __riscv_vse32_v_i32m8(p, v, vl);
            p += vl;
            remaining -= vl;
        }
    }

    while (hp <= N) {
        int x = sx[hp];
        int y = sy[hp];
        if ((unsigned)x < (unsigned)H && (unsigned)y < (unsigned)W) {
            times[x * W + y] = 0;
            ++seeded;
        }
        ++hp;
    }

    return seeded;
}
