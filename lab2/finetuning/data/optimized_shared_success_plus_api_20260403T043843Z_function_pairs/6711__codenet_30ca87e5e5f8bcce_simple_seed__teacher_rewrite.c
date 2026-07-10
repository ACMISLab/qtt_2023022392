/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6711
 * Dataset record id: teacher::codenet_30ca87e5e5f8bcce_simple_seed::grounded_direct_v1
 * sample_id: codenet_30ca87e5e5f8bcce_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int column_consensus_score(const int *logg, const int *fie, int h, int w) {
    int total = 0;
    for (int col = 0; col < w; ++col) {
        int match = 0;
        for (int row = 0; row < h; ++row) {
            match += (logg[row] == fie[row * w + col]);
        }
        int mismatch = h - match;
        total += (match >= mismatch) ? match : mismatch;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_consensus_score(const int *logg, const int *fie, int h, int w)
{
    if (h <= 0 || w <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)w);
    vint32m1_t vtot = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int col = 0; col < w; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(w - col));
        vint32m1_t vmatch = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int row = 0; row < h; ++row) {
            const int32_t *row_base = (const int32_t *)(fie + (size_t)row * (size_t)w + (size_t)col);
            vint32m1_t vrow = __riscv_vle32_v_i32m1(row_base, vl);
            vint32m1_t vlog = __riscv_vmv_v_x_i32m1((int32_t)logg[row], vl);
            vbool32_t m = __riscv_vmseq_vv_i32m1_b32(vrow, vlog, vl);
            vmatch = __riscv_vadd_vv_i32m1(vmatch, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
        }

        vint32m1_t vmismatch = __riscv_vrsub_vx_i32m1(vmatch, h, vl);
        vint32m1_t vbest = __riscv_vmax_vv_i32m1(vmatch, vmismatch, vl);
        vtot = __riscv_vadd_vv_i32m1_tu(vtot, vtot, vbest, vl);

        col += (int)vl;
    }

    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vtot, vzero2, vlmax);
    int32_t sum_buf = 0;
    __riscv_vse32_v_i32m1(&sum_buf, vsum, (size_t)1);
    return (int)sum_buf;
}
