/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2963
 * Dataset record id: teacher::codenet_6d4ea533631b661e_simple_seed::grounded_direct_v1
 * sample_id: codenet_6d4ea533631b661e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void init_prime_flags(int *p, int lim) {
    for (int i = 0; i < lim; ++i) {
        p[i] = (i > 1) && ((i == 2) || ((i & 1) != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_prime_flags(int *p, int lim)
{
    if (lim <= 0) return;

    p[0] = 0;
    if (lim > 1) p[1] = 0;
    if (lim > 2) p[2] = 1;

    for (int i = 3; i < lim; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(lim - i));
        const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        const vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
        const vint32m1_t idx = __riscv_vadd_vx_i32m1(vid_i, i, vl);
        const vint32m1_t v = __riscv_vand_vx_i32m1(idx, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)p + i, v, vl);

        i += (int)vl;
    }
}
