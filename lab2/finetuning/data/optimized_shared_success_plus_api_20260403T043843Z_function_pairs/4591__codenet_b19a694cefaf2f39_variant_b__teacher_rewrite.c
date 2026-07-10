/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4591
 * Dataset record id: teacher::codenet_b19a694cefaf2f39_variant_b::grounded_direct_v1
 * sample_id: codenet_b19a694cefaf2f39_variant_b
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
int count_equal_2x2_windows(const int *src, int rows, int cols, int src_stride,
                            int target, int *window_sums, int sums_stride) {
    int matches = 0;

    if (rows < 2 || cols < 2) {
        return 0;
    }

    for (int r = 0; r + 1 < rows; ++r) {
        for (int c = 0; c + 1 < cols; ++c) {
            int sum = 0;
            for (int dr = 0; dr < 2; ++dr) {
                const int *p = src + (r + dr) * src_stride + c;
                for (int dc = 0; dc < 2; ++dc) {
                    sum += p[dc];
                }
            }
            window_sums[r * sums_stride + c] = sum;
            if (sum == target) {
                ++matches;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_equal_2x2_windows(const int *src, int rows, int cols, int src_stride, int target, int *window_sums, int sums_stride)
{
    int matches = 0;

    if (rows < 2 || cols < 2) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vlmax);
    const vuint32m1_t vone_u = __riscv_vmv_v_x_u32m1(1u, vlmax);

    for (int r = 0; r + 1 < rows; ++r) {
        const int *row0 = src + r * src_stride;
        const int *row1 = src + (r + 1) * src_stride;
        int *out_row = window_sums + r * sums_stride;
        int c = 0;
        int limit = cols - 1;
        vuint32m1_t vacc = vzero_u;

        while (c < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));
            vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

            vint32m1_t vs0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vint32m1_t vs1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vs0, vs1, vl);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
            vuint32m1_t inc = __riscv_vmerge_vvm_u32m1(vzero_u, vone_u, meq, vl);
            vacc = __riscv_vadd_vv_u32m1_tu(vacc, vacc, inc, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vsum, vl);

            c += (int)vl;
        }

        const vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero_u, vlmax);
        matches += (int)__riscv_vmv_x_s_u32m1_u32(red);
    }

    return matches;
}
