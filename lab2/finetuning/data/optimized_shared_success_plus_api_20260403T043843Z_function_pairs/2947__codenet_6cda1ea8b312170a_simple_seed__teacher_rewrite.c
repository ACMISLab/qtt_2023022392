/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2947
 * Dataset record id: teacher::codenet_6cda1ea8b312170a_simple_seed::grounded_direct_v1
 * sample_id: codenet_6cda1ea8b312170a_simple_seed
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
void solve(int n, int r, int *card) {
    int limit = (r < n) ? r : n;
    for (int i = 0; i < n; ++i) {
        card[i] = n - i;
    }
    for (int i = 0; i < limit; ++i) {
        card[i] = card[i] - 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int n, int r, int *card)
{
    if (n <= 0) return;
    int limit = (r < n) ? r : n;

    uint32_t *out = (uint32_t *)card;
    size_t i = 0;
    size_t nn = (size_t)n;

    if (limit <= 0) {
        while (i < nn) {
            size_t vl = __riscv_vsetvl_e32m1(nn - i);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vbase = __riscv_vmv_v_x_u32m1((uint32_t)n - (uint32_t)i, vl);
            vuint32m1_t vval = __riscv_vsub_vv_u32m1(vbase, vid, vl);
            __riscv_vse32_v_u32m1(out + i, vval, vl);
            i += vl;
        }
        return;
    }

    uint32_t ulimit = (uint32_t)limit;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e32m1(nn - i);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vbase = __riscv_vmv_v_x_u32m1((uint32_t)n - (uint32_t)i, vl);
        vuint32m1_t vval = __riscv_vsub_vv_u32m1(vbase, vid, vl);

        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t m_ge = __riscv_vmsgeu_vx_u32m1_b32(vidx, ulimit, vl);
        vuint32m1_t ones = __riscv_vmv_v_x_u32m1(1, vl);
        vuint32m1_t dec = __riscv_vmerge_vxm_u32m1(ones, 0, m_ge, vl);
        vval = __riscv_vsub_vv_u32m1(vval, dec, vl);

        __riscv_vse32_v_u32m1(out + i, vval, vl);
        i += vl;
    }
}
