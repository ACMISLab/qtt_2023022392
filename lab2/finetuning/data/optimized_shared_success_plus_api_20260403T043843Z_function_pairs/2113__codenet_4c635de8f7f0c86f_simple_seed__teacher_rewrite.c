/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2113
 * Dataset record id: teacher::codenet_4c635de8f7f0c86f_simple_seed::grounded_direct_v1
 * sample_id: codenet_4c635de8f7f0c86f_simple_seed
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
int count_regions_scan(int r, int c, int *restrict m, int ld,
                       void (*bfs)(int, int, int *, int)) {
    int ans = 0;
    for (int i = 1; i <= r; ++i) {
        int row_base = i * ld;
        for (int j = 1; j <= c; ++j) {
            int active = (m[row_base + j] != 0);
            ans += active;
            if (active) {
                bfs(i, j, m, ld);
            }
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_regions_scan(int r, int c, int *restrict m, int ld, void (*bfs)(int, int, int *, int))
{
    int ans = 0;

    for (int i = 1; i <= r; ++i) {
        int row_base = i * ld;
        int j = 1;

        while (j <= c) {
            int remaining = c - j + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            const int32_t *p = (const int32_t *)(m + row_base + j);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            long first = __riscv_vfirst_m_b32(mnz, vl);
            if (first < 0) {
                j += (int)vl;
                continue;
            }

            j += (int)first;

            if (m[row_base + j] != 0) {
                ans += 1;
                bfs(i, j, m, ld);
            }

            j += 1;
        }
    }

    return ans;
}
