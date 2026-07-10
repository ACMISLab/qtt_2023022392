/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1235
 * Dataset record id: teacher::codenet_2b9708dd6a175793_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b9708dd6a175793_simple_seed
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
void create(int max, _Bool *restrict prime) {
    for (int i = 0; i <= max; ++i) {
        prime[i] = (i == 2 || (i >= 3 && (i & 1))) ? 1 : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void create(int max, _Bool *restrict prime) {
    if (max < 0) {
        return;
    }

    prime[0] = 0;
    if (max >= 1) {
        prime[1] = 0;
    }
    if (max >= 2) {
        prime[2] = 1;
    }
    if (max < 3) {
        return;
    }

    unsigned char *p = (unsigned char *)prime;

    int i = 3;
    while (i <= max) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(max - i + 1));
        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vuint8m1_t v = __riscv_vand_vx_u8m1(vid, 1u, vl);
        v = __riscv_vxor_vx_u8m1(v, (unsigned)(i & 1), vl);
        __riscv_vse8_v_u8m1(p + i, v, vl);
        i += (int)vl;
    }
}
