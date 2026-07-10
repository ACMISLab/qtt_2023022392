/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1802
 * Dataset record id: teacher::codenet_4085b59e7f691eb8_simple_seed::grounded_direct_v1
 * sample_id: codenet_4085b59e7f691eb8_simple_seed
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
void set_deck(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        a[i] = n - i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void set_deck(int *a, int n)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vout = __riscv_vrsub_vx_u32m1(vidx, (uint32_t)(n - i), vl);
        __riscv_vse32_v_u32m1((uint32_t *)(a + i), vout, vl);
        i += (int)vl;
    }
}
