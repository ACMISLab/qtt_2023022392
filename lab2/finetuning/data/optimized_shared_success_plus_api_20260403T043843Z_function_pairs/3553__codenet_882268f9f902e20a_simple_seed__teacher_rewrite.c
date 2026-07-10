/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3553
 * Dataset record id: teacher::codenet_882268f9f902e20a_simple_seed::grounded_direct_v1
 * sample_id: codenet_882268f9f902e20a_simple_seed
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
void getcard(int *card, int n) {
    for (int i = 1; i <= n; ++i) {
        card[i] = n + 1 - i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void getcard(int *card, int n)
{
    if (n <= 0) return;

    int32_t *out = (int32_t *)card + 1;
    int32_t base = (int32_t)(n + 1);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);

        vint32m1_t idx = __riscv_vadd_vx_i32m1(vid, (int32_t)(i + 1), vl);
        vint32m1_t vbase = __riscv_vmv_v_x_i32m1(base, vl);
        vint32m1_t vout = __riscv_vsub_vv_i32m1(vbase, idx, vl);
        __riscv_vse32_v_i32m1(out + i, vout, vl);

        i += (int)vl;
    }
}
