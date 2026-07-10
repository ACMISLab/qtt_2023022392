/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0991
 * Dataset record id: teacher::codenet_228c940be31c9972_simple_seed::grounded_direct_v1
 * sample_id: codenet_228c940be31c9972_simple_seed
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
int count_puddles(int h, int w, int *restrict map, void (*dfs)(int *restrict, int, int, int, int)) {
    int ans = 0;
    for (int idx = 0; idx < h * w; ++idx) {
        if (map[idx] == 1) {
            dfs(map, h, w, idx / w, idx % w);
            ans++;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_puddles(int h, int w, int *restrict map, void (*dfs)(int *restrict, int, int, int, int))
{
    int ans = 0;
    int n = h * w;
    int idx = 0;

    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(map + idx), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        ptrdiff_t first = __riscv_vfirst_m_b32(m, vl);
        if (first < 0) {
            idx += (int)vl;
            continue;
        }

        idx += (int)first;
        if (map[idx] == 1) {
            dfs(map, h, w, idx / w, idx % w);
            ans++;
        }
        idx++;
    }

    return ans;
}
