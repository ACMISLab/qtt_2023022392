/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4562
 * Dataset record id: teacher::codenet_b0397f6a53ca7d41_simple_seed::grounded_direct_v1
 * sample_id: codenet_b0397f6a53ca7d41_simple_seed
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
void dfs(int *map, int h, int w) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        int v = map[i];
        map[i] = (v == 1) ? 0 : v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs(int *map, int h, int w)
{
    int n = h * w;
    if (n <= 0) return;

    int i = 0;
    int32_t *p = (int32_t *)map;
    size_t vlmax = __riscv_vsetvlmax_e32m1();

    while ((size_t)(n - i) >= vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vlmax);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
        v = __riscv_vmerge_vxm_i32m1(v, 0, m, vlmax);
        __riscv_vse32_v_i32m1(p + i, v, vlmax);
        i += (int)vlmax;
    }

    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        v = __riscv_vmerge_vxm_i32m1(v, 0, m, vl);
        __riscv_vse32_v_i32m1(p + i, v, vl);
    }
}
