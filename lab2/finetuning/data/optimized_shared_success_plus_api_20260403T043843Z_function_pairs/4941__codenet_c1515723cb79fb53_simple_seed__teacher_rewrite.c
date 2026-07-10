/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4941
 * Dataset record id: teacher::codenet_c1515723cb79fb53_simple_seed::grounded_direct_v1
 * sample_id: codenet_c1515723cb79fb53_simple_seed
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
void digit_pair_diff(const int *h, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = h[n - 1 - i] - h[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void digit_pair_diff(const int *h, int *out, int n)
{
    const int32_t *hp = (const int32_t *)h;
    int32_t *op = (int32_t *)out;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const vint32m1_t v_head = __riscv_vle32_v_i32m1(hp + i, vl);

        const int tail_base = n - i - (int)vl;
        const vint32m1_t v_tail_fwd = __riscv_vle32_v_i32m1(hp + tail_base, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t rid = __riscv_vrsub_vx_u32m1(vid, (uint32_t)(vl - 1), vl);
        const vint32m1_t v_tail = __riscv_vrgather_vv_i32m1(v_tail_fwd, rid, vl);

        const vint32m1_t v_out = __riscv_vsub_vv_i32m1(v_tail, v_head, vl);
        __riscv_vse32_v_i32m1(op + i, v_out, vl);
        i += (int)vl;
    }
}
