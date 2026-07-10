/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1893
 * Dataset record id: teacher::codenet_43f1e9c518c0260d_simple_seed::grounded_direct_v1
 * sample_id: codenet_43f1e9c518c0260d_simple_seed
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
void init(int *a, int b) {
    for (int i = 1; i <= b; ++i) {
        a[i] = b - i + 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *a, int b)
{
    if (b <= 0) {
        return;
    }

    int i = 1;
    int remaining = b;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        const int base = b - i + 1;
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vbase = __riscv_vmv_v_x_u32m1((uint32_t)base, vl);
        const vuint32m1_t vvals = __riscv_vsub_vv_u32m1(vbase, vid, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(a + i), vvals, vl);
        i += (int)vl;
        remaining -= (int)vl;
    }
}
