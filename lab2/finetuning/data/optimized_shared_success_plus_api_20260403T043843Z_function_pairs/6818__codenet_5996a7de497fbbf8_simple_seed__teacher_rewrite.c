/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6818
 * Dataset record id: teacher::codenet_5996a7de497fbbf8_simple_seed::grounded_direct_v1
 * sample_id: codenet_5996a7de497fbbf8_simple_seed
 * split: val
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
void update_dp2_from_odd_p(const int *p, int *dp2, int n) {
    for (int i = 0; i < n; ++i) {
        int pv = p[i];
        int oldv = dp2[i];
        int cand = pv + 1;
        dp2[i] = ((pv & 1) && (oldv > cand)) ? cand : oldv;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_dp2_from_odd_p(const int *p, int *dp2, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vl);
        vint32m1_t vold = __riscv_vle32_v_i32m1((const int32_t *)(dp2 + i), vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vp, 1, vl);

        vbool32_t m_old_gt_cand = __riscv_vmsgt_vv_i32m1_b32(vold, vcand, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vp, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);

        vbool32_t m_update = __riscv_vmand_mm_b32(m_odd, m_old_gt_cand, vl);

        __riscv_vse32_v_i32m1_m(m_update, (int32_t *)(dp2 + i), vcand, vl);

        i += (int)vl;
    }
}
