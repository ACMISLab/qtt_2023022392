/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5896
 * Dataset record id: teacher::codenet_f99fd58bd31956ec_simple_seed::grounded_direct_v1
 * sample_id: codenet_f99fd58bd31956ec_simple_seed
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
void update_deck_simple(int n, int r, int deck[50]) {
    if (n > 50) n = 50;
    if (r > n) r = n;
    for (int i = 0; i < n; ++i) {
        deck[i] = n - i;
    }
    for (int i = 0; i < r; ++i) {
        deck[i] = deck[i] - 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_deck_simple(int n, int r, int deck[50])
{
    if (n > 50) n = 50;
    if (r > n) r = n;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t v = __riscv_vrsub_vx_u32m1(idx, (uint32_t)n, vl);

        if (r > 0) {
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(idx, (uint32_t)r, vl);
            v = __riscv_vsub_vx_u32m1_m(m, v, 1u, vl);
        }

        __riscv_vse32_v_u32m1((uint32_t *)(deck + i), v, vl);
        i += (int)vl;
    }
}
