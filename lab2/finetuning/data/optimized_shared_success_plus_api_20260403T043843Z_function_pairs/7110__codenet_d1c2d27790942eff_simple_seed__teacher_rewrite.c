/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7110
 * Dataset record id: teacher::codenet_d1c2d27790942eff_simple_seed::grounded_direct_v1
 * sample_id: codenet_d1c2d27790942eff_simple_seed
 * split: val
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
int find_max_drop_pos(const int *restrict a, int L, int R) {
    int ret = L;
    int ma = 1;
    for (int i = L - 1; i < R; ++i) {
        int d = a[i] - a[i + 1];
        if (ma <= d) {
            ret = i + 1;
            ma = d;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_max_drop_pos(const int *restrict a, int L, int R)
{
    int ret = L;
    int ma = 1;

    int i = L - 1;
    while (i < R) {
        int remaining = R - i;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(a + i + 1), vl);
        vint32m1_t vd = __riscv_vsub_vv_i32m1(va, vb, vl);

        vint32m1_t vmax_init = __riscv_vmv_s_x_i32m1((int32_t)0x80000000, vl);
        vint32m1_t vmax_v = __riscv_vredmax_vs_i32m1_i32m1(vd, vmax_init, vl);
        int local_max = __riscv_vmv_x_s_i32m1_i32(vmax_v);

        if (local_max > ma || local_max == ma) {
            int target = (local_max > ma) ? local_max : ma;
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vd, target, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vpos = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
            vuint32m1_t vpos_m = __riscv_vmerge_vvm_u32m1(vzero, vpos, meq, vl);

            vuint32m1_t vpos_init = __riscv_vmv_s_x_u32m1(0u, vl);
            vuint32m1_t vpos_red = __riscv_vredmax_vs_u32m1_u32m1(vpos_m, vpos_init, vl);
            uint32_t last_pos = __riscv_vmv_x_s_u32m1_u32(vpos_red);

            if (local_max > ma) {
                ma = local_max;
            }
            ret = (int)last_pos;
        }

        i += (int)vl;
    }

    return ret;
}
