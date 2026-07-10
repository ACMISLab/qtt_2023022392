/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3975
 * Dataset record id: teacher::codenet_9859434dd79f1450_variant_b::grounded_direct_v1
 * sample_id: codenet_9859434dd79f1450_variant_b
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
int count_neighborhood_windows(const int *matrix, int rows, int cols, int center_limit, int neighborhood_threshold) {
    if (!matrix || rows < 3 || cols < 3) {
        return 0;
    }

    int count = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int center = matrix[r * cols + c];
            if (center > center_limit) {
                continue;
            }

            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += row_ptr[c + dc];
                }
            }

            if (sum >= neighborhood_threshold) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_windows(const int *matrix, int rows, int cols, int center_limit, int neighborhood_threshold)
{
    if (!matrix || rows < 3 || cols < 3) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vcount = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1 = matrix + (r - 1) * cols;
        const int *row_0 = matrix + r * cols;
        const int *row_p1 = matrix + (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t vm1_l = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c - 1), vl);
            vint32m1_t vm1_m = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c), vl);
            vint32m1_t vm1_r = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c + 1), vl);

            vint32m1_t v0_l = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c - 1), vl);
            vint32m1_t v0_m = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c), vl);
            vint32m1_t v0_r = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c + 1), vl);

            vint32m1_t vp1_l = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c - 1), vl);
            vint32m1_t vp1_m = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c), vl);
            vint32m1_t vp1_r = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c + 1), vl);

            vint32m1_t vrow_m1 = __riscv_vadd_vv_i32m1(vm1_l, vm1_m, vl);
            vrow_m1 = __riscv_vadd_vv_i32m1(vrow_m1, vm1_r, vl);

            vint32m1_t vrow_0 = __riscv_vadd_vv_i32m1(v0_l, v0_m, vl);
            vrow_0 = __riscv_vadd_vv_i32m1(vrow_0, v0_r, vl);

            vint32m1_t vrow_p1 = __riscv_vadd_vv_i32m1(vp1_l, vp1_m, vl);
            vrow_p1 = __riscv_vadd_vv_i32m1(vrow_p1, vp1_r, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vrow_m1, vrow_0, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vrow_p1, vl);

            vbool32_t m_center = __riscv_vmsle_vx_i32m1_b32(v0_m, center_limit, vl);
            vbool32_t m_sum = __riscv_vmsge_vx_i32m1_b32(vsum, neighborhood_threshold, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_center, m_sum, vl);
            vcount = __riscv_vadd_vx_u32m1_m(m, vcount, 1u, vl);

            c += (int)vl;
        }
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vcount, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
