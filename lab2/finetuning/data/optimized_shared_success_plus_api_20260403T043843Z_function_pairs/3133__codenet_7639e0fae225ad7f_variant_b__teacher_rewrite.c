/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3133
 * Dataset record id: teacher::codenet_7639e0fae225ad7f_variant_b::grounded_direct_v1
 * sample_id: codenet_7639e0fae225ad7f_variant_b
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
int count_cross_neighborhood_matches(const int *grid, int rows, int cols, int stride, int a, int b, int n) {
    int target = n - a - b;
    int count = 0;

    for (int i = 1; i < rows - 1; ++i) {
        const int *prev = grid + (i - 1) * stride;
        const int *curr = grid + i * stride;
        const int *next = grid + (i + 1) * stride;

        for (int j = 1; j < cols - 1; ++j) {
            int cross_sum = curr[j] + prev[j] + next[j] + curr[j - 1] + curr[j + 1];
            if (cross_sum == target) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_cross_neighborhood_matches(const int *grid, int rows, int cols, int stride, int a, int b, int n)
{
    int target = n - a - b;
    if (rows < 3 || cols < 3) {
        return 0;
    }

    const int inner_cols = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_cols);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < rows - 1; ++i) {
        const int *prev = grid + (i - 1) * stride;
        const int *curr = grid + i * stride;
        const int *next = grid + (i + 1) * stride;

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

            vint32m1_t vcurr = __riscv_vle32_v_i32m1((const int32_t *)(curr + j), vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev + j), vl);
            vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)(next + j), vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(curr + (j - 1)), vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(curr + (j + 1)), vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(vcurr, vprev, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(vnext, vleft, vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(s0, s1, vl);
            vint32m1_t cross = __riscv_vadd_vv_i32m1(s2, vright, vl);

            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(cross, target, vl);
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t inc = __riscv_vmerge_vvm_i32m1(zeros, ones, m, vl);
            vcount = __riscv_vadd_vv_i32m1(vcount, inc, vl);

            j += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
