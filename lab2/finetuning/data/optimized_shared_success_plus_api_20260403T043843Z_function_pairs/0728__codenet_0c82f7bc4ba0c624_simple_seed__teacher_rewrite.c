/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0728
 * Dataset record id: teacher::codenet_0c82f7bc4ba0c624_simple_seed::grounded_direct_v1
 * sample_id: codenet_0c82f7bc4ba0c624_simple_seed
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
void mark_land_as_sea(int *restrict m, int width, int height, int land, int sea) {
    int i = 0;
    int total = width * height;
    while (i < total) {
        int v = m[i];
        m[i] = (v == land) ? sea : v;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_land_as_sea(int *restrict m, int width, int height, int land, int sea)
{
    int total = width * height;
    if (total <= 0) {
        return;
    }

    const int32_t land32 = (int32_t)land;
    const int32_t sea32 = (int32_t)sea;

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        vbool32_t mask = __riscv_vmseq_vx_i32m1_b32(v, land32, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(v, sea32, mask, vl);
        __riscv_vse32_v_i32m1((int32_t *)(m + i), out, vl);
        i += (int)vl;
    }
}
