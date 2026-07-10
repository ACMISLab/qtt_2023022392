/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1534
 * Dataset record id: teacher::codenet_36b541fe40d1db9f_simple_seed::grounded_direct_v1
 * sample_id: codenet_36b541fe40d1db9f_simple_seed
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
int count_ponds(int h, int w, int *restrict map, void (*dfs)(int *restrict, int, int, int, int)) {
    int ans = 0;
    for (int i = 0; i < h; ++i) {
        int row_base = i * w;
        for (int j = 0; j < w; ++j) {
            int idx = row_base + j;
            if (map[idx] == 1) {
                dfs(map, h, w, i, j);
                ans += 1;
            }
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_ponds(int h, int w, int *restrict map, void (*dfs)(int *restrict, int, int, int, int))
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    int ans = 0;

    for (int i = 0; i < h; ++i) {
        int row_base = i * w;
        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - j));
            const int32_t *rowp = (const int32_t *)(map + row_base + j);
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);

            long off = __riscv_vfirst_m_b32(m, vl);
            if (off < 0) {
                j += (int)vl;
                continue;
            }

            int jj = j + (int)off;
            int idx = row_base + jj;
            if (map[idx] == 1) {
                dfs(map, h, w, i, jj);
                ans += 1;
            }
            j = jj + 1;
        }
    }

    return ans;
}
