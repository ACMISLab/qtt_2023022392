/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4702
 * Dataset record id: teacher::codenet_b654d8ace5322f0b_simple_seed::grounded_direct_v1
 * sample_id: codenet_b654d8ace5322f0b_simple_seed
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
void compact_unmatched_down_5cols(int H, int (*restrict grid)[5], const int (*restrict score_grid)[5]) {
    for (int j = 0; j < 5; ++j) {
        int top = H - 1;
        for (int i = H - 1; i >= 0; --i) {
            if (grid[i][j] != score_grid[i][j]) {
                grid[top][j] = grid[i][j];
                --top;
            }
        }
        for (int i = top; i >= 0; --i) {
            grid[i][j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_unmatched_down_5cols(int H, int (*restrict grid)[5], const int (*restrict score_grid)[5])
{
    const ptrdiff_t stride_bytes = (ptrdiff_t)(5 * (ptrdiff_t)sizeof(int));
    if (H <= 0) return;

    for (int j = 0; j < 5; ++j) {
        int top = H - 1;

        for (int i = H - 1; i >= 0; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i + 1));

            vint32m1_t vg =
                __riscv_vlse32_v_i32m1((const int32_t *)&grid[i][j], -stride_bytes, vl);
            vint32m1_t vs =
                __riscv_vlse32_v_i32m1((const int32_t *)&score_grid[i][j], -stride_bytes, vl);

            vbool32_t m = __riscv_vmsne_vv_i32m1_b32(vg, vs, vl);
            size_t cnt = __riscv_vcpop_m_b32(m, vl);
            if (cnt) {
                vint32m1_t vc = __riscv_vcompress_vm_i32m1(vg, m, vl);
                __riscv_vsse32_v_i32m1((int32_t *)&grid[top][j], -stride_bytes, vc, cnt);
                top -= (int)cnt;
            }

            i -= (int)vl;
        }

        for (int i = top; i >= 0; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i + 1));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)&grid[i][j], -stride_bytes, vz, vl);
            i -= (int)vl;
        }
    }
}
