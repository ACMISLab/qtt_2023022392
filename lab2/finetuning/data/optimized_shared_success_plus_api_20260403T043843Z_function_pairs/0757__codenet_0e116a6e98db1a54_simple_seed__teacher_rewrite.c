/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0757
 * Dataset record id: teacher::codenet_0e116a6e98db1a54_simple_seed::grounded_direct_v1
 * sample_id: codenet_0e116a6e98db1a54_simple_seed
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
int bfs(int sx, int sy, int power, int h, int w, int *mindist) {
    const int inf = 0x3f3f3f3f;
    int rows = h + 2;
    int cols = w + 2;
    int total = rows * cols;

    for (int i = 0; i < total; ++i) {
        mindist[i] = inf;
    }

    if (sx < 0 || sx >= rows || sy < 0 || sy >= cols) {
        return -1;
    }

    mindist[sx * cols + sy] = 0;
    (void)power;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int sx, int sy, int power, int h, int w, int *mindist)
{
    const int inf = 0x3f3f3f3f;
    int rows = h + 2;
    int cols = w + 2;
    int total = rows * cols;

    if (total > 0) {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
            vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
            __riscv_vse32_v_i32m8((int32_t *)mindist + i, v, vl);
            i += (int)vl;
        }
    }

    if (sx < 0 || sx >= rows || sy < 0 || sy >= cols) {
        return -1;
    }

    mindist[sx * cols + sy] = 0;
    (void)power;
    return 0;
}
