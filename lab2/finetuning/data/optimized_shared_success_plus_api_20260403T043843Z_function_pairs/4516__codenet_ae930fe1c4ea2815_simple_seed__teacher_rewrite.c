/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4516
 * Dataset record id: teacher::codenet_ae930fe1c4ea2815_simple_seed::grounded_direct_v1
 * sample_id: codenet_ae930fe1c4ea2815_simple_seed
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
void calc(int n, int r, int *card) {
    int top = 0;
    int i;

    for (i = 0; i < n; ++i) {
        card[top] = i + 1;
        ++top;
    }

    for (i = 0; i < r && top > 0; ++i) {
        --top;
        card[top] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void calc(int n, int r, int *card)
{
    int i = 0;
    for (; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vout = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        __riscv_vse32_v_u32m1((uint32_t *)(void *)(card + i), vout, vl);

        i += (int)vl;
    }

    int top = i;
    if (top <= 0 || r <= 0) return;

    int t = (r < top) ? r : top;
    int start = top - t;

    for (i = start; i < top; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(top - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(card + i), vz, vl);
        i += (int)vl;
    }
}
