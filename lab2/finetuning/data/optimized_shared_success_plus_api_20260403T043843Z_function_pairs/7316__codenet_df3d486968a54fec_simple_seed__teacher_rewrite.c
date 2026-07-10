/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7316
 * Dataset record id: teacher::codenet_df3d486968a54fec_simple_seed::grounded_direct_v1
 * sample_id: codenet_df3d486968a54fec_simple_seed
 * split: test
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
int bfs(int x, int y, int h, int w, int target, int *step) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        step[i] = -1;
    }

    if (x >= 0 && x < h && y >= 0 && y < w) {
        step[x * w + y] = 0;
    }

    if (target >= 0 && target < n) {
        return step[target];
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int x, int y, int h, int w, int target, int *step)
{
    int n = h * w;

    int i = 0;
    int32_t *p = (int32_t *)step;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vlmax);
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1(p + i, vneg1, vl);
        i += (int)vl;
    }

    if (x >= 0 && x < h && y >= 0 && y < w) {
        step[x * w + y] = 0;
    }

    if (target >= 0 && target < n) {
        return step[target];
    }
    return -1;
}
