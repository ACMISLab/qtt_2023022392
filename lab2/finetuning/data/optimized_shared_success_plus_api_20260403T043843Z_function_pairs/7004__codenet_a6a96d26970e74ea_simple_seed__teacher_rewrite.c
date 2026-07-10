/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7004
 * Dataset record id: teacher::codenet_a6a96d26970e74ea_simple_seed::grounded_direct_v1
 * sample_id: codenet_a6a96d26970e74ea_simple_seed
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
void destroy(int H, int W, const int *restrict table, int *restrict done) {
    for (int i = 0; i < H; ++i) {
        int base = i * W;
        for (int j = 0; j < W; ++j) {
            done[base + j] = 0;
        }
        for (int j = 0; j + 2 < W; ++j) {
            int a = table[base + j];
            int b = table[base + j + 1];
            int c = table[base + j + 2];
            int mark = (a == b && c == a);
            done[base + j] |= mark;
            done[base + j + 1] |= mark;
            done[base + j + 2] |= mark;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void destroy(int H, int W, const int *restrict table, int *restrict done)
{
    if (H <= 0 || W <= 0) return;

    for (int i = 0; i < H; ++i) {
        int base = i * W;

        int j0 = 0;
        while (j0 < W) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - j0));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(done + base + j0), vz, vl);
            j0 += (int)vl;
        }

        if (W >= 3) {
            int j = 0;
            while (j < W - 2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(W - 2 - j));

                const int32_t *tptr = (const int32_t *)(table + base + j);
                vint32m1_t va = __riscv_vle32_v_i32m1(tptr, vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1(tptr + 1, vl);
                vint32m1_t vc = __riscv_vle32_v_i32m1(tptr + 2, vl);

                vbool32_t m_ab = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                vbool32_t m_ac = __riscv_vmseq_vv_i32m1_b32(va, vc, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_ab, m_ac, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vmark = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);

                int32_t *d0 = (int32_t *)(done + base + j);
                vint32m1_t vd0 = __riscv_vle32_v_i32m1(d0, vl);
                vd0 = __riscv_vor_vv_i32m1(vd0, vmark, vl);
                __riscv_vse32_v_i32m1(d0, vd0, vl);

                int32_t *d1 = (int32_t *)(done + base + j + 1);
                vint32m1_t vd1 = __riscv_vle32_v_i32m1(d1, vl);
                vd1 = __riscv_vor_vv_i32m1(vd1, vmark, vl);
                __riscv_vse32_v_i32m1(d1, vd1, vl);

                int32_t *d2 = (int32_t *)(done + base + j + 2);
                vint32m1_t vd2 = __riscv_vle32_v_i32m1(d2, vl);
                vd2 = __riscv_vor_vv_i32m1(vd2, vmark, vl);
                __riscv_vse32_v_i32m1(d2, vd2, vl);

                j += (int)vl;
            }
        }
    }
}
