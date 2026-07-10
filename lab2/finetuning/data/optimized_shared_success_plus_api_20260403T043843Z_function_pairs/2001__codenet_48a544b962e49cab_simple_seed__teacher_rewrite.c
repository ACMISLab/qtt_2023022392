/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2001
 * Dataset record id: teacher::codenet_48a544b962e49cab_simple_seed::grounded_direct_v1
 * sample_id: codenet_48a544b962e49cab_simple_seed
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
void init_parent(int *restrict parent, int n)
{
    for (int i = 0; i < n; ++i)
    {
        parent[i] = i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_parent(int *restrict parent, int n)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t v = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(parent + i), v, vl);
        i += (int)vl;
    }
}
