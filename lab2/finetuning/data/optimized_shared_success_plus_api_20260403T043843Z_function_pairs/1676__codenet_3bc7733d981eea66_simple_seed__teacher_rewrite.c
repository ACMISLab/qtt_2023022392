/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1676
 * Dataset record id: teacher::codenet_3bc7733d981eea66_simple_seed::grounded_direct_v1
 * sample_id: codenet_3bc7733d981eea66_simple_seed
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
void toggle_row_prefix(int *map, int cols, int x, int m)
{
    int base = x * cols;
    for (int i = 0; i < m; ++i)
    {
        *(map + base + i) = (*(map + base + i) == 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void toggle_row_prefix(int *map, int cols, int x, int m)
{
    int base = x * cols;
    int i = 0;
    while (i < m)
    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(map + base + i), vl);
        vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, is_zero, vl);
        __riscv_vse32_v_i32m1((int32_t *)(map + base + i), out, vl);
        i += (int)vl;
    }
}
