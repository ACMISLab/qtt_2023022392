/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3718
 * Dataset record id: teacher::codenet_8f0530d0b66f55d1_simple_seed::grounded_direct_v1
 * sample_id: codenet_8f0530d0b66f55d1_simple_seed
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
int sum_done_and_clear(int H, int W, const int *restrict done, int *restrict table) {
    int ans = 0;
    int n = (H > 0 && W > 0) ? H * W : 0;
    for (int idx = 0; idx < n; ++idx) {
        int v = table[idx];
        int m = (done[idx] != 0);
        ans += m ? v : 0;
        table[idx] = m ? 0 : v;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_done_and_clear(int H, int W, const int *restrict done, int *restrict table)
{
    int n = (H > 0 && W > 0) ? (H * W) : 0;
    if (n <= 0) {
        return 0;
    }

    const int32_t *const done32 = (const int32_t *)done;
    int32_t *const table32 = (int32_t *)table;

    const size_t un = (size_t)n;
    const size_t vl = __riscv_vsetvl_e32m1(un);

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    size_t idx = 0;
    for (; idx + vl <= un; idx += vl) {
        const vint32m1_t v_done = __riscv_vle32_v_i32m1(done32 + idx, vl);
        const vint32m1_t v_tab = __riscv_vle32_v_i32m1(table32 + idx, vl);

        const vbool32_t m_done = __riscv_vmsne_vx_i32m1_b32(v_done, 0, vl);

        const vint32m1_t v_sel = __riscv_vmerge_vvm_i32m1(vzero, v_tab, m_done, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v_sel, vl);

        const vint32m1_t v_out = __riscv_vmerge_vxm_i32m1(v_tab, 0, m_done, vl);
        __riscv_vse32_v_i32m1(table32 + idx, v_out, vl);
    }

    int tail_sum = 0;
    for (; idx < un; ++idx) {
        const int v = (int)table32[idx];
        if (done32[idx] != 0) {
            tail_sum += v;
            table32[idx] = 0;
        }
    }

    const vint32m1_t v_ans = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    const int ans = (int)__riscv_vmv_x_s_i32m1_i32(v_ans);
    return ans + tail_sum;
}
