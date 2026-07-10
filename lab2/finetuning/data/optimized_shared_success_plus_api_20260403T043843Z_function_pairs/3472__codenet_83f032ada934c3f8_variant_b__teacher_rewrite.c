/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3472
 * Dataset record id: teacher::codenet_83f032ada934c3f8_variant_b::grounded_direct_v1
 * sample_id: codenet_83f032ada934c3f8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int count_neighborhood_quads(const int *grid, int rows, int cols, int stride, int target_sum)
{
    if (!grid || rows < 2 || cols < 2 || stride < cols) {
        return 0;
    }

    int hits = 0;
    for (int r = 0; r < rows - 1; ++r) {
        const int *top = grid + r * stride;
        const int *bottom = top + stride;
        for (int c = 0; c < cols - 1; ++c) {
            int block_sum = top[c] + top[c + 1] + bottom[c] + bottom[c + 1];
            if (block_sum == target_sum) {
                ++hits;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_quads(const int *grid, int rows, int cols, int stride, int target_sum)
{
    if (!grid || rows < 2 || cols < 2 || stride < cols) {
        return 0;
    }

    const int count = cols - 1;
    const size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    const int vl_i = (int)vl;

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    int hits = 0;

    for (int r = 0; r < rows - 1; ++r) {
        const int *top = grid + r * stride;
        const int *bottom = top + stride;

        vint32m1_t vcnt = vzero;
        int c = 0;
        for (; c + vl_i <= count; c += vl_i) {
            vint32m1_t vtop0 = __riscv_vle32_v_i32m1((const int32_t *)(top + c), vl);
            vint32m1_t vtop1 = __riscv_vle32_v_i32m1((const int32_t *)(top + c + 1), vl);
            vint32m1_t vbot0 = __riscv_vle32_v_i32m1((const int32_t *)(bottom + c), vl);
            vint32m1_t vbot1 = __riscv_vle32_v_i32m1((const int32_t *)(bottom + c + 1), vl);

            vint32m1_t vsum_top = __riscv_vadd_vv_i32m1(vtop0, vtop1, vl);
            vint32m1_t vsum_bot = __riscv_vadd_vv_i32m1(vbot0, vbot1, vl);
            vint32m1_t vblock_sum = __riscv_vadd_vv_i32m1(vsum_top, vsum_bot, vl);

            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vblock_sum, (int32_t)target_sum, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);
        hits += (int)__riscv_vmv_x_s_i32m1_i32(vred);

        for (; c < count; ++c) {
            int block_sum = top[c] + top[c + 1] + bottom[c] + bottom[c + 1];
            if (block_sum == target_sum) {
                ++hits;
            }
        }
    }

    return hits;
}
