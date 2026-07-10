/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5745
 * Dataset record id: teacher::codenet_ec4c4845bf648f6a_simple_seed::grounded_direct_v1
 * sample_id: codenet_ec4c4845bf648f6a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int update_ans_if_complete(int cur_r, int r, int c, const int *board, int ans) {
    if (cur_r == r) {
        int res = 0;
        for (int cc = 0; cc < c; cc++) {
            int c_cnt = 0;
            for (int rr = 0; rr < r; rr++) {
                if (board[rr * c + cc] == 1) {
                    c_cnt++;
                }
            }
            res += (c_cnt > r / 2) ? c_cnt : (r - c_cnt);
        }
        if (res > ans) {
            ans = res;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_ans_if_complete(int cur_r, int r, int c, const int *board, int ans)
{
    if (cur_r != r) {
        return ans;
    }

    const int half = r / 2;

    const size_t vl = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint32m1_t vacc = vzero;

    int cc = 0;
    while (cc < c) {
        const uint32_t rem = (uint32_t)(c - cc);
        const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

        vint32m1_t vcnt = vzero;
        for (int rr = 0; rr < r; rr++) {
            const int32_t *rowp = (const int32_t *)(board + (rr * c + cc));
            const vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, rowp, vl);
            const vbool32_t m_eq1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);

            const vint32m1_t vinc_base = __riscv_vmerge_vxm_i32m1(vzero, 1, m_active, vl);
            const vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vinc_base, m_eq1, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vl);
        }

        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vcnt, half, vl);
        const vint32m1_t vother = __riscv_vsub_vv_i32m1(vr, vcnt, vl);
        vint32m1_t vbest = __riscv_vmerge_vvm_i32m1(vother, vcnt, m_gt, vl);
        vbest = __riscv_vmerge_vvm_i32m1(vzero, vbest, m_active, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vbest, vl);

        cc += (int)vl;
    }

    const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    const int res = __riscv_vmv_x_s_i32m1_i32(vsum);

    if (res > ans) {
        ans = res;
    }
    return ans;
}
