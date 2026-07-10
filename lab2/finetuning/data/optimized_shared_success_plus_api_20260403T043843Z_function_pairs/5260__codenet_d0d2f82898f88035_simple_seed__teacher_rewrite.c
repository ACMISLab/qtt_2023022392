/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5260
 * Dataset record id: teacher::codenet_d0d2f82898f88035_simple_seed::grounded_direct_v1
 * sample_id: codenet_d0d2f82898f88035_simple_seed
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
void settle_columns_upward(int n, int (*restrict in)[5]) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i + 1 < n; ++i) {
            for (int j = 0; j < 5; ++j) {
                int a = in[i][j];
                int b = in[i + 1][j];
                int do_swap = (a == 0) && (b != 0);
                in[i][j] = do_swap ? b : a;
                in[i + 1][j] = do_swap ? a : b;
                changed |= do_swap;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void settle_columns_upward(int n, int (*restrict in)[5])
{
    if (n <= 1) return;

    int changed = 1;
    while (changed) {
        changed = 0;

        for (int i = 0; i + 1 < n; ++i) {
            size_t col = 0;
            while (col < 5) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(5 - col));

                const int32_t *pa = (const int32_t *)(in[i] + (int)col);
                const int32_t *pb = (const int32_t *)(in[i + 1] + (int)col);

                vint32m1_t va = __riscv_vle32_v_i32m1(pa, vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1(pb, vl);

                vbool32_t ma0 = __riscv_vmseq_vx_i32m1_b32(va, 0, vl);
                vbool32_t mbnz = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
                vbool32_t mswap = __riscv_vmand_mm_b32(ma0, mbnz, vl);

                vint32m1_t va_new = __riscv_vmerge_vvm_i32m1(va, vb, mswap, vl);
                vint32m1_t vb_new = __riscv_vmerge_vvm_i32m1(vb, va, mswap, vl);

                __riscv_vse32_v_i32m1((int32_t *)(in[i] + (int)col), va_new, vl);
                __riscv_vse32_v_i32m1((int32_t *)(in[i + 1] + (int)col), vb_new, vl);
                changed |= (__riscv_vcpop_m_b32(mswap, vl) != 0);

                col += vl;
            }
        }
    }
}
