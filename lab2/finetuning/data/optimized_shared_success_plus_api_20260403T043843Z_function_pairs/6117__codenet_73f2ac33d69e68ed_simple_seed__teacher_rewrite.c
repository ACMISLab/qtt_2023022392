/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6117
 * Dataset record id: teacher::codenet_73f2ac33d69e68ed_simple_seed::whitelist_strict_v1
 * sample_id: codenet_73f2ac33d69e68ed_simple_seed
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
void bfs(int *mp, int h, int w, int inf, int x, int y) {
    int total = h * w;
    for (int i = 0; i < total; ++i) {
        mp[i] = inf;
    }
    if (x >= 0 && x < h && y >= 0 && y < w) {
        mp[x * w + y] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bfs(int *mp, int h, int w, int inf, int x, int y) {
    const int total = h * w;
    if (total > 0) {
        int *base = mp;
        const size_t n = (size_t)total;

        size_t idx = 0;
        while (idx < n) {
            const size_t vl = __riscv_vsetvl_e32m8(n - idx);
            const vint32m8_t vfill = __riscv_vmv_v_x_i32m8(inf, vl);
            __riscv_vse32_v_i32m8(base + idx, vfill, vl);
            idx += vl;
        }
    }

    if (x >= 0 && x < h && y >= 0 && y < w) {
        mp[x * w + y] = 0;
    }
}
