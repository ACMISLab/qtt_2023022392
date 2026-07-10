/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0890
 * Dataset record id: teacher::codenet_1896a3308664cd77_simple_seed::grounded_direct_v1
 * sample_id: codenet_1896a3308664cd77_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void initG(int *g_sizes) {
    for (int i = 0; i < 10; ++i) {
        g_sizes[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void initG(int *g_sizes)
{
    int32_t *p = (int32_t *)g_sizes;
    size_t remaining = 10;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        __riscv_vse32_v_i32m1(p, __riscv_vmv_v_x_i32m1(0, vl), vl);
        p += vl;
        remaining -= vl;
    }
}
