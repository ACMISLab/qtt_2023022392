/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6831
 * Dataset record id: teacher::codenet_616642e4b9d162b0_simple_seed::grounded_direct_v1
 * sample_id: codenet_616642e4b9d162b0_simple_seed
 * split: val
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
int count_rows_with_nonzero_run_ge3(const int (*restrict board)[5], int H) {
    int count = 0;
    for (int i = 0; i < H; ++i) {
        int prev = board[i][0];
        int head = 0;
        int tail = 1;
        int ans_head = 0;
        int ans_tail = 1;
        for (int j = 1; j < 5; ++j) {
            int v = board[i][j];
            int same = (v == prev) && (prev != 0);
            int next_head = same ? head : j;
            int next_tail = same ? (tail + 1) : (j + 1);
            int next_prev = same ? prev : v;
            int cur_len = next_tail - next_head;
            int best_len = ans_tail - ans_head;
            int better = cur_len > best_len;

            head = next_head;
            tail = next_tail;
            prev = next_prev;
            ans_head = better ? next_head : ans_head;
            ans_tail = better ? next_tail : ans_tail;
        }
        count += (ans_tail - ans_head >= 3);
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_rows_with_nonzero_run_ge3(const int (*restrict board)[5], int H)
{
    if (H <= 0) {
        return 0;
    }

    const ptrdiff_t row_stride_bytes = (ptrdiff_t)(5 * sizeof(int));
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)H);
    vuint32m1_t vcount = __riscv_vmv_v_x_u32m1(0, vlmax);
    const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    const vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vlmax);

    int i = 0;
    while (i < H) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(H - i));
        const int32_t *base = (const int32_t *)&board[i][0];

        vint32m1_t v0 = __riscv_vlse32_v_i32m1(base + 0, row_stride_bytes, vl);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1(base + 1, row_stride_bytes, vl);
        vint32m1_t v2 = __riscv_vlse32_v_i32m1(base + 2, row_stride_bytes, vl);
        vint32m1_t v3 = __riscv_vlse32_v_i32m1(base + 3, row_stride_bytes, vl);
        vint32m1_t v4 = __riscv_vlse32_v_i32m1(base + 4, row_stride_bytes, vl);

        vbool32_t nz0 = __riscv_vmsne_vx_i32m1_b32(v0, 0, vl);
        vbool32_t nz1 = __riscv_vmsne_vx_i32m1_b32(v1, 0, vl);
        vbool32_t nz2 = __riscv_vmsne_vx_i32m1_b32(v2, 0, vl);

        vbool32_t eq01 = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);
        vbool32_t eq12 = __riscv_vmseq_vv_i32m1_b32(v1, v2, vl);
        vbool32_t eq23 = __riscv_vmseq_vv_i32m1_b32(v2, v3, vl);
        vbool32_t eq34 = __riscv_vmseq_vv_i32m1_b32(v3, v4, vl);

        vbool32_t run0 = __riscv_vmand_mm_b32(eq01, eq12, vl);
        run0 = __riscv_vmand_mm_b32(run0, nz0, vl);

        vbool32_t run1 = __riscv_vmand_mm_b32(eq12, eq23, vl);
        run1 = __riscv_vmand_mm_b32(run1, nz1, vl);

        vbool32_t run2 = __riscv_vmand_mm_b32(eq23, eq34, vl);
        run2 = __riscv_vmand_mm_b32(run2, nz2, vl);

        vbool32_t any = __riscv_vmor_mm_b32(run0, run1, vl);
        any = __riscv_vmor_mm_b32(any, run2, vl);

        vuint32m1_t vincr = __riscv_vmerge_vvm_u32m1(vzero, vone, any, vl);
        vcount = __riscv_vadd_vv_u32m1(vcount, vincr, vl);
        i += (int)vl;
    }

    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vcount, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}
