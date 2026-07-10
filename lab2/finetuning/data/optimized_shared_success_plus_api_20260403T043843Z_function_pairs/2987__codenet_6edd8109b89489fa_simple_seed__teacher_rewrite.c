/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2987
 * Dataset record id: teacher::codenet_6edd8109b89489fa_simple_seed::grounded_direct_v1
 * sample_id: codenet_6edd8109b89489fa_simple_seed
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
void backfill_vec_columns(int n, int (*restrict vec)[5]) {
    for (int i = n - 1; i >= 1; --i) {
        for (int j = 0; j < 5; ++j) {
            int dst = vec[i][j];
            int need = (dst == -1);
            int filled = 0;
            for (int k = i - 1; k >= 0; --k) {
                int src = vec[k][j];
                int take = need && !filled && (src > 0);
                dst = take ? src : dst;
                vec[k][j] = take ? -1 : src;
                filled |= take;
            }
            vec[i][j] = dst;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void backfill_vec_columns(int n, int (*restrict vec)[5])
{
    if (n <= 1) return;

    const size_t vl = __riscv_vsetvl_e32m1(5);
    const vint32m1_t v_minus1 = __riscv_vmv_v_x_i32m1(-1, vl);

    for (int i = n - 1; i >= 1; --i) {
        int32_t *row_i = (int32_t *)&vec[i][0];
        vint32m1_t dst_v = __riscv_vle32_v_i32m1(row_i, vl);

        vbool32_t need = __riscv_vmseq_vx_i32m1_b32(dst_v, -1, vl);
        if (__riscv_vcpop_m_b32(need, vl) == 0) {
            continue;
        }

        for (int k = i - 1; k >= 0; --k) {
            int32_t *row_k = (int32_t *)&vec[k][0];
            vint32m1_t src_v = __riscv_vle32_v_i32m1(row_k, vl);

            vbool32_t pos = __riscv_vmsgt_vx_i32m1_b32(src_v, 0, vl);
            vbool32_t take = __riscv_vmand_mm_b32(need, pos, vl);

            dst_v = __riscv_vmerge_vvm_i32m1(dst_v, src_v, take, vl);
            src_v = __riscv_vmerge_vvm_i32m1(src_v, v_minus1, take, vl);
            __riscv_vse32_v_i32m1(row_k, src_v, vl);

            need = __riscv_vmand_mm_b32(need, __riscv_vmnot_m_b32(take, vl), vl);
            if (__riscv_vcpop_m_b32(need, vl) == 0) break;
        }

        __riscv_vse32_v_i32m1(row_i, dst_v, vl);
    }
}
