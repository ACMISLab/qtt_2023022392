/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3771
 * Dataset record id: teacher::codenet_90db483848e94111_simple_seed::grounded_direct_v1
 * sample_id: codenet_90db483848e94111_simple_seed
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
void init(int n, int *deck, int *deck_size) {
    int i;
    *deck_size = 0;
    for (i = n; i >= 1; --i) {
        deck[*deck_size] = i;
        ++(*deck_size);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int n, int *deck, int *deck_size)
{
    *deck_size = 0;
    if (n <= 0) return;

    int pos = 0;
    while (pos < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - pos));
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vout =
            __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vidx, (uint32_t)-1, vl),
                                  (uint32_t)(n - pos), vl);
        __riscv_vse32_v_u32m1((uint32_t *)deck + pos, vout, vl);
        pos += (int)vl;
    }

    *deck_size = n;
}
