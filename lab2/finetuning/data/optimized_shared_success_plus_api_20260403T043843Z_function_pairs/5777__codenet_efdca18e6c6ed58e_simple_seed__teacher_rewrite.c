/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5777
 * Dataset record id: teacher::codenet_efdca18e6c6ed58e_simple_seed::grounded_direct_v1
 * sample_id: codenet_efdca18e6c6ed58e_simple_seed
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
int simple_seed_max_concat(int *restrict in, int n) {
    int ret = 0;
    while (n > 0) {
        int max_idx = 0;
        int max_val = in[0];
        for (int i = 1; i < n; ++i) {
            int v = in[i];
            int better = (v > max_val);
            max_val = better ? v : max_val;
            max_idx = better ? i : max_idx;
        }
        ret = ret * 10 + max_val;
        --n;
        in[max_idx] = in[n];
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_max_concat(int *restrict in, int n)
{
    int ret = 0;
    while (n > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vuint32m1_t vpos_u32 = __riscv_vid_v_u32m1(vl);
        vint32m1_t vpos_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vpos_u32);

        const vint32m1_t vimin = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vl);
        const vint32m1_t vimax = __riscv_vmv_v_x_i32m1(2147483647, vl);

        vint32m1_t vmaxv = vimin;
        vint32m1_t vidxv = __riscv_vmv_v_x_i32m1(0, vl);

        for (int base = 0; base < n; base += (int)vl) {
            size_t remaining = (size_t)(n - base);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vpos_u32, (unsigned int)remaining, vl);

            const int32_t *ptr = (const int32_t *)(in + base);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(m, ptr, vl);
            vint32m1_t idx = __riscv_vadd_vx_i32m1(vpos_i32, base, vl);

            vbool32_t mgt = __riscv_vmsgt_vv_i32m1_b32(v, vmaxv, vl);
            vbool32_t mbetter = __riscv_vmand_mm_b32(mgt, m, vl);

            vmaxv = __riscv_vmerge_vvm_i32m1(vmaxv, v, mbetter, vl);
            vidxv = __riscv_vmerge_vvm_i32m1(vidxv, idx, mbetter, vl);
        }

        const int max_val = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(vmaxv, vimin, vl));
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vmaxv, max_val, vl);

        vint32m1_t idx_sel = __riscv_vmerge_vvm_i32m1(vimax, vidxv, meq, vl);
        const int max_idx = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmin_vs_i32m1_i32m1(idx_sel, vimax, vl));

        ret = ret * 10 + max_val;
        --n;
        in[max_idx] = in[n];
    }
    return ret;
}
