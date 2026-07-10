/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4857
 * Dataset record id: teacher::codenet_be1a9e4b00cd4e4b_variant_b::grounded_direct_v1
 * sample_id: codenet_be1a9e4b00cd4e4b_variant_b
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
int count_target_2x2_blocks(const int *matrix, int rows, int cols, int stride, int target_sum) {
    int matches = 0;
    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows - 1; ++r) {
        const int *top = matrix + r * stride;
        const int *bottom = top + stride;
        for (int c = 0; c < cols - 1; ++c) {
            int block_sum = top[c] + top[c + 1] + bottom[c] + bottom[c + 1];
            if (block_sum == target_sum) {
                ++matches;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_2x2_blocks(const int *matrix, int rows, int cols, int stride, int target_sum)
{
    int matches = 0;
    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols) {
        return 0;
    }

    int count = cols - 1;
    for (int r = 0; r < rows - 1; ++r) {
        const int *top = matrix + r * stride;
        const int *bottom = top + stride;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int c = 0; c < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - c));
            vint32m1_t vtop0 = __riscv_vle32_v_i32m1((const int32_t *)(top + c), vl);
            vint32m1_t vtop1 = __riscv_vle32_v_i32m1((const int32_t *)(top + c + 1), vl);
            vint32m1_t vbot0 = __riscv_vle32_v_i32m1((const int32_t *)(bottom + c), vl);
            vint32m1_t vbot1 = __riscv_vle32_v_i32m1((const int32_t *)(bottom + c + 1), vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vtop0, vtop1, vl),
                                                    __riscv_vadd_vv_i32m1(vbot0, vbot1, vl), vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target_sum, vl);
            vacc = __riscv_vadd_vx_i32m1_m(meq, vacc, 1, vl);
            c += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vlmax);
        matches += __riscv_vmv_x_s_i32m1_i32(vs);
    }

    return matches;
}
