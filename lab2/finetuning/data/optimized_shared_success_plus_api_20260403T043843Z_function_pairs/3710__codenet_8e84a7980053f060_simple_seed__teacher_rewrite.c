/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3710
 * Dataset record id: teacher::codenet_8e84a7980053f060_simple_seed::grounded_direct_v1
 * sample_id: codenet_8e84a7980053f060_simple_seed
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
void build_max_min_from_hole(int l, int hole[restrict static 10], int *restrict out_max, int *restrict out_min) {
    int max = 0;
    int min = 0;
    int high_place = 1;
    int low_place = 1;

    for (int i = 1; i < l; ++i) {
        high_place *= 10;
    }

    for (int l2 = l; l2 > 0; --l2) {
        int m = 0;
        int picked = 0;

        for (int i = 9; i >= 0; --i) {
            int has = hole[i] > 0;
            int take = (!picked) && has;
            hole[i] -= take;
            m = take ? i : m;
            picked |= has;
        }

        max += m * high_place;
        min += m * low_place;
        high_place /= 10;
        low_place *= 10;
    }

    *out_max = max;
    *out_min = min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_max_min_from_hole(int l, int hole[restrict static 10], int *restrict out_max, int *restrict out_min)
{
    int max = 0;
    int min = 0;
    int high_place = 1;
    int low_place = 1;

    for (int i = 1; i < l; ++i) {
        high_place *= 10;
    }

    const size_t vl10 = __riscv_vsetvl_e32m4((size_t)10);

    for (int l2 = l; l2 > 0; --l2) {
        int m = 0;
        if (vl10 >= 10) {
            vint32m4_t v = __riscv_vlse32_v_i32m4((const int32_t *)(hole + 9), (ptrdiff_t)-(int)sizeof(int), vl10);
            vbool8_t hasmask = __riscv_vmsgt_vx_i32m4_b8(v, 0, vl10);
            long first = __riscv_vfirst_m_b8(hasmask, vl10);
            if (first >= 0 && first < 10) {
                m = 9 - (int)first;
                hole[m] -= 1;
            }
        } else {
            int picked = 0;
            for (int i = 9; i >= 0; --i) {
                int has = hole[i] > 0;
                int take = (!picked) && has;
                hole[i] -= take;
                m = take ? i : m;
                picked |= has;
            }
        }

        max += m * high_place;
        min += m * low_place;
        high_place /= 10;
        low_place *= 10;
    }

    *out_max = max;
    *out_min = min;
}
