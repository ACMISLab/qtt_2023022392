/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1711
 * Dataset record id: teacher::codenet_3cfb93d41ff5d5a0_simple_seed::grounded_direct_v1
 * sample_id: codenet_3cfb93d41ff5d5a0_simple_seed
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
int dfs(int stx, int sty, int h, int w, int *used){
    int i;
    int total = h * w;
    for (i = 0; i < total; ++i) {
        used[i] = -1;
    }
    used[stx * w + sty] = 0;
    return used[stx * w + sty];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs(int stx, int sty, int h, int w, int *used)
{
    int total = h * w;

    if (total > 0) {
        int32_t *p = (int32_t *)used;
        size_t n = (size_t)total;
        size_t off = 0;
        while (off < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - off);
            vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(p + off, v, vl);
            off += vl;
        }
    }

    used[stx * w + sty] = 0;
    return 0;
}
