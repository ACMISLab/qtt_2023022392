/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1215
 * Dataset record id: teacher::codenet_2b26eaad1bc48b76_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b26eaad1bc48b76_simple_seed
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
int dfs(int *used, int h, int w, int stx, int sty){
    int i;
    int total = h * w;
    for (i = 0; i < total; ++i) {
        used[i] = -1;
    }
    used[stx * w + sty] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs(int *used, int h, int w, int stx, int sty)
{
    int total = h * w;

    int remaining = total;
    int32_t *p = (int32_t *)used;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(p, vneg1, vl);
        p += (int)vl;
        remaining -= (int)vl;
    }

    used[stx * w + sty] = 0;
    return 0;
}
