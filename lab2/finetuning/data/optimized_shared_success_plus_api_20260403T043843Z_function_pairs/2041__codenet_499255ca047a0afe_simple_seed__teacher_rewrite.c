/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2041
 * Dataset record id: teacher::codenet_499255ca047a0afe_simple_seed::grounded_direct_v1
 * sample_id: codenet_499255ca047a0afe_simple_seed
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
void eratos(int n, _Bool *restrict prime) {
    for (int i = 0; i <= n; ++i) {
        prime[i] = (i == 2) || (i >= 3 && (i & 1));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int n, _Bool *restrict prime)
{
    if (n < 0) return;

    if (n >= 0) prime[0] = (_Bool)0;
    if (n >= 1) prime[1] = (_Bool)0;
    if (n >= 2) prime[2] = (_Bool)1;
    if (n < 3) return;

    uint8_t *dst = (uint8_t *)prime;
    int i = 3;
    while (i <= n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i + 1));

        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vid = __riscv_vadd_vx_u8m1(vid, (uint8_t)i, vl);
        vid = __riscv_vand_vx_u8m1(vid, (uint8_t)1, vl);

        __riscv_vse8_v_u8m1(dst + i, vid, vl);
        i += (int)vl;
    }
}
