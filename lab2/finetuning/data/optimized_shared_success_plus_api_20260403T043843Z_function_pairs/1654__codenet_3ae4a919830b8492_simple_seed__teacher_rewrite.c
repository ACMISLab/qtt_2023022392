/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1654
 * Dataset record id: teacher::codenet_3ae4a919830b8492_simple_seed::grounded_direct_v1
 * sample_id: codenet_3ae4a919830b8492_simple_seed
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
int accumulate_equal_window_sum(const int *restrict row, int W, int delta, int now) {
    for (int w = 1; delta + w <= W + 1; ++w) {
        int ok = 1;
        for (int noww = w + 1; noww <= w + delta - 1; ++noww) {
            ok = (row[noww] == row[w]) ? ok : 0;
        }
        now += ok ? (delta * row[w]) : 0;
    }
    return now;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_equal_window_sum(const int *restrict row, int W, int delta, int now)
{
    int end = W + 1 - delta;
    if (end < 1) {
        return now;
    }

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)end);
    vint32m1_t sum_acc = __riscv_vmv_v_x_i32m1(0, vl_acc);

    for (int w = 1; w <= end; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - w + 1));
        vint32m1_t vbase = __riscv_vle32_v_i32m1((const int32_t *)(row + w), vl);

        vbool32_t okmask;
        if (delta <= 1) {
            okmask = __riscv_vmseq_vv_i32m1_b32(vbase, vbase, vl);
        } else {
            vint32m1_t vtmp1 = __riscv_vle32_v_i32m1((const int32_t *)(row + w + 1), vl);
            okmask = __riscv_vmseq_vv_i32m1_b32(vtmp1, vbase, vl);
            for (int j = 2; j <= delta - 1; ++j) {
                vint32m1_t vtmp = __riscv_vle32_v_i32m1((const int32_t *)(row + w + j), vl);
                vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vtmp, vbase, vl);
                okmask = __riscv_vmand_mm_b32(okmask, meq, vl);
            }
        }

        vint32m1_t vprod = __riscv_vmul_vx_i32m1(vbase, (int32_t)delta, vl);
        vbool32_t m_not_ok = __riscv_vmnot_m_b32(okmask, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vxm_i32m1(vprod, 0, m_not_ok, vl);
        sum_acc = __riscv_vadd_vv_i32m1(sum_acc, vcontrib, vl);

        w += (int)vl;
    }

    __riscv_vsetvl_e32m1(vl_acc);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(sum_acc, vzero, vl_acc);
    now += __riscv_vmv_x_s_i32m1_i32(vred);

    return now;
}
