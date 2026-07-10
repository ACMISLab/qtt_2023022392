/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0841
 * Dataset record id: teacher::codenet_1378d335c078d277_simple_seed::grounded_direct_v1
 * sample_id: codenet_1378d335c078d277_simple_seed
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
int codenet_simple_seed(int h, const int *table, int *table_cp) {
    int ans = 0;
    int limit = (h + 1) * 3;
    for (int k = 0; k < limit; ++k) {
        int i = h - k / 3;
        int j = (k % 3) + 1;
        int base = i * 5 + j;
        if (table[base] != 0 && table[base - 1] == table[base] && table[base] == table[base + 1]) {
            ans += table_cp[base - 1] + table_cp[base] + table_cp[base + 1];
            table_cp[base - 1] = 0;
            table_cp[base] = 0;
            table_cp[base + 1] = 0;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed(int h, const int *table, int *table_cp)
{
    int rows = h + 1;
    if (rows <= 0) return 0;
    const int32_t *table32 = (const int32_t *)table;
    int32_t *cp32 = (int32_t *)table_cp;

    ptrdiff_t stride = (ptrdiff_t)(5 * sizeof(int32_t));
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)rows);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < rows; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
        const int32_t *trow = table32 + (size_t)i * 5;
        int32_t *crow = cp32 + (size_t)i * 5;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        {
            vint32m1_t tl = __riscv_vlse32_v_i32m1(trow + 0, stride, vl);
            vint32m1_t tc = __riscv_vlse32_v_i32m1(trow + 1, stride, vl);
            vint32m1_t tr = __riscv_vlse32_v_i32m1(trow + 2, stride, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(tc, 0, vl);
            m = __riscv_vmand_mm_b32(m, __riscv_vmseq_vv_i32m1_b32(tl, tc, vl), vl);
            m = __riscv_vmand_mm_b32(m, __riscv_vmseq_vv_i32m1_b32(tr, tc, vl), vl);

            vint32m1_t c0 = __riscv_vlse32_v_i32m1(crow + 0, stride, vl);
            vint32m1_t c1 = __riscv_vlse32_v_i32m1(crow + 1, stride, vl);
            vint32m1_t c2 = __riscv_vlse32_v_i32m1(crow + 2, stride, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(c0, c1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, c2, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vsum, vl);

            __riscv_vsse32_v_i32m1_m(m, crow + 0, stride, vzero, vl);
            __riscv_vsse32_v_i32m1_m(m, crow + 1, stride, vzero, vl);
            __riscv_vsse32_v_i32m1_m(m, crow + 2, stride, vzero, vl);
        }

        {
            vint32m1_t tl = __riscv_vlse32_v_i32m1(trow + 1, stride, vl);
            vint32m1_t tc = __riscv_vlse32_v_i32m1(trow + 2, stride, vl);
            vint32m1_t tr = __riscv_vlse32_v_i32m1(trow + 3, stride, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(tc, 0, vl);
            m = __riscv_vmand_mm_b32(m, __riscv_vmseq_vv_i32m1_b32(tl, tc, vl), vl);
            m = __riscv_vmand_mm_b32(m, __riscv_vmseq_vv_i32m1_b32(tr, tc, vl), vl);

            vint32m1_t c0 = __riscv_vlse32_v_i32m1(crow + 1, stride, vl);
            vint32m1_t c1 = __riscv_vlse32_v_i32m1(crow + 2, stride, vl);
            vint32m1_t c2 = __riscv_vlse32_v_i32m1(crow + 3, stride, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(c0, c1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, c2, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vsum, vl);

            __riscv_vsse32_v_i32m1_m(m, crow + 1, stride, vzero, vl);
            __riscv_vsse32_v_i32m1_m(m, crow + 2, stride, vzero, vl);
            __riscv_vsse32_v_i32m1_m(m, crow + 3, stride, vzero, vl);
        }

        {
            vint32m1_t tl = __riscv_vlse32_v_i32m1(trow + 2, stride, vl);
            vint32m1_t tc = __riscv_vlse32_v_i32m1(trow + 3, stride, vl);
            vint32m1_t tr = __riscv_vlse32_v_i32m1(trow + 4, stride, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(tc, 0, vl);
            m = __riscv_vmand_mm_b32(m, __riscv_vmseq_vv_i32m1_b32(tl, tc, vl), vl);
            m = __riscv_vmand_mm_b32(m, __riscv_vmseq_vv_i32m1_b32(tr, tc, vl), vl);

            vint32m1_t c0 = __riscv_vlse32_v_i32m1(crow + 2, stride, vl);
            vint32m1_t c1 = __riscv_vlse32_v_i32m1(crow + 3, stride, vl);
            vint32m1_t c2 = __riscv_vlse32_v_i32m1(crow + 4, stride, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(c0, c1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, c2, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vsum, vl);

            __riscv_vsse32_v_i32m1_m(m, crow + 2, stride, vzero, vl);
            __riscv_vsse32_v_i32m1_m(m, crow + 3, stride, vzero, vl);
            __riscv_vsse32_v_i32m1_m(m, crow + 4, stride, vzero, vl);
        }

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t ans32 = 0;
    __riscv_vse32_v_i32m1(&ans32, vred, 1);
    return (int)ans32;
}
