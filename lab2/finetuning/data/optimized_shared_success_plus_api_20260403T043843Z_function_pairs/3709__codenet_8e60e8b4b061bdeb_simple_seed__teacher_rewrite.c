/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3709
 * Dataset record id: teacher::codenet_8e60e8b4b061bdeb_simple_seed::grounded_direct_v1
 * sample_id: codenet_8e60e8b4b061bdeb_simple_seed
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
int expand_and_find_target(const char *mp, unsigned char *vis, int *step, int n, int target_idx) {
    int i;
    for (i = 0; i < n; ++i) {
        if (mp[i] != 'X' && vis[i] == 0) {
            vis[i] = 1;
            step[i] = step[i] + 1;
            if (i == target_idx) {
                return step[i];
            }
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_and_find_target(const char *mp, unsigned char *vis, int *step, int n, int target_idx)
{
    if (n <= 0) {
        return -1;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        int rel = target_idx - i;
        bool check_target = (rel >= 0) && ((size_t)rel < vl);
        bool do_return = false;
        if (check_target) {
            do_return = (mp[target_idx] != 'X' && vis[target_idx] == (unsigned char)0);
            vl = __riscv_vsetvl_e8m1((size_t)(rel + 1));
        }

        const uint8_t *mp_ptr = (const uint8_t *)(mp + i);
        const uint8_t *vis_ptr = (const uint8_t *)(vis + i);

        vuint8m1_t vmp = __riscv_vle8_v_u8m1(mp_ptr, vl);
        vuint8m1_t vvis = __riscv_vle8_v_u8m1(vis_ptr, vl);

        vbool8_t m_notx = __riscv_vmsne_vx_u8m1_b8(vmp, (uint8_t)'X', vl);
        vbool8_t m_vis0 = __riscv_vmseq_vx_u8m1_b8(vvis, (uint8_t)0, vl);
        vbool8_t m = __riscv_vmand_mm_b8(m_notx, m_vis0, vl);

        vuint8m1_t vone8 = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1_m(m, (uint8_t *)(vis + i), vone8, vl);

        vint32m4_t vstep = __riscv_vle32_v_i32m4((const int32_t *)(step + i), vl);
        vint32m4_t vstep_inc = __riscv_vadd_vx_i32m4(vstep, 1, vl);
        __riscv_vse32_v_i32m4_m(m, (int32_t *)(step + i), vstep_inc, vl);

        if (check_target && do_return) {
            return step[target_idx];
        }

        i += (int)vl;
    }

    return -1;
}
