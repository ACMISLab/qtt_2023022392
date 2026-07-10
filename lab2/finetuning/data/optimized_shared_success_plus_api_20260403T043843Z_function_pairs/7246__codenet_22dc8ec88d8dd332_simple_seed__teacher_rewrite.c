/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7246
 * Dataset record id: teacher::codenet_22dc8ec88d8dd332_simple_seed::grounded_direct_v1
 * sample_id: codenet_22dc8ec88d8dd332_simple_seed
 * split: test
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
int check_row_all_equal_nonzero(const int (*restrict ban)[5], int H) {
    int flag = 0;
    for (int i = 0; i < H; ++i) {
        int b0 = ban[i][0];
        int b1 = ban[i][1];
        int b2 = ban[i][2];
        int b3 = ban[i][3];
        int b4 = ban[i][4];

        int h00 = (b0 != 0) && (b0 == b1);
        int h01 = (b1 != 0) && (b1 == b2);
        int h02 = (b2 != 0) && (b2 == b3);
        int h03 = (b3 != 0) && (b3 == b4);

        int h10 = h00 && h01;
        int h11 = h01 && h02;
        int h12 = h02 && h03;
        int h20 = h10 && h11;
        int h21 = h11 && h12;
        int h30 = h20 && h21;

        flag |= h30;
    }
    return flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_row_all_equal_nonzero(const int (*restrict ban)[5], int H)
{
    if (H <= 0) {
        return 0;
    }

    const ptrdiff_t row_stride_bytes = (ptrdiff_t)(5 * (int)sizeof(int32_t));

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)H);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < H) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(H - i));
        const int32_t *base = (const int32_t *)&ban[i][0];

        vint32m1_t b0 = __riscv_vlse32_v_i32m1(base + 0, row_stride_bytes, vl);
        vint32m1_t b1 = __riscv_vlse32_v_i32m1(base + 1, row_stride_bytes, vl);
        vint32m1_t b2 = __riscv_vlse32_v_i32m1(base + 2, row_stride_bytes, vl);
        vint32m1_t b3 = __riscv_vlse32_v_i32m1(base + 3, row_stride_bytes, vl);
        vint32m1_t b4 = __riscv_vlse32_v_i32m1(base + 4, row_stride_bytes, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(b0, 0, vl);
        vint32m1_t vnz = __riscv_vmerge_vxm_i32m1(vzero, 1, mnz, vl);

        vbool32_t meq01 = __riscv_vmseq_vv_i32m1_b32(b0, b1, vl);
        vbool32_t meq12 = __riscv_vmseq_vv_i32m1_b32(b1, b2, vl);
        vbool32_t meq23 = __riscv_vmseq_vv_i32m1_b32(b2, b3, vl);
        vbool32_t meq34 = __riscv_vmseq_vv_i32m1_b32(b3, b4, vl);

        vint32m1_t veq01 = __riscv_vmerge_vxm_i32m1(vzero, 1, meq01, vl);
        vint32m1_t veq12 = __riscv_vmerge_vxm_i32m1(vzero, 1, meq12, vl);
        vint32m1_t veq23 = __riscv_vmerge_vxm_i32m1(vzero, 1, meq23, vl);
        vint32m1_t veq34 = __riscv_vmerge_vxm_i32m1(vzero, 1, meq34, vl);

        vint32m1_t vhit = __riscv_vand_vv_i32m1(vnz, veq01, vl);
        vhit = __riscv_vand_vv_i32m1(vhit, veq12, vl);
        vhit = __riscv_vand_vv_i32m1(vhit, veq23, vl);
        vhit = __riscv_vand_vv_i32m1(vhit, veq34, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vhit, vl);

        i += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t total = __riscv_vmv_x_s_i32m1_i32(vred);
    return total != 0;
}
