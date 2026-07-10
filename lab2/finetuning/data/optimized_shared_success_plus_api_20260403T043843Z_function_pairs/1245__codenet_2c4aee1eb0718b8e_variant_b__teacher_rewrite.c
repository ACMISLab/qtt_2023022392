/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1245
 * Dataset record id: teacher::codenet_2c4aee1eb0718b8e_variant_b::grounded_direct_v1
 * sample_id: codenet_2c4aee1eb0718b8e_variant_b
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
int count_weighted_4x4_blocks(const int *matrix, int rows, int cols, int target_sum) {
    int count = 0;
    for (int br = 0; br < rows; br += 4) {
        for (int bc = 0; bc < cols; bc += 4) {
            int sum = 0;
            int cells = 0;
            for (int r = 0; r < 4; ++r) {
                int rr = br + r;
                if (rr >= rows) {
                    break;
                }
                const int *row_ptr = matrix + rr * cols;
                for (int c = 0; c < 4; ++c) {
                    int cc = bc + c;
                    if (cc >= cols) {
                        break;
                    }
                    sum += row_ptr[cc] * (1 + ((r + c) & 1));
                    ++cells;
                }
            }
            if (cells == 16 && sum == target_sum) {
                ++count;
            }
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_weighted_4x4_blocks(const int *matrix, int rows, int cols, int target_sum)
{
    if (rows < 4 || cols < 4) return 0;

    const int32_t w_even_arr[4] = {1, 2, 1, 2};
    const int32_t w_odd_arr[4] = {2, 1, 2, 1};

    size_t vl = __riscv_vsetvl_e32m2(4);
    vint32m2_t w_even = __riscv_vle32_v_i32m2(w_even_arr, vl);
    vint32m2_t w_odd = __riscv_vle32_v_i32m2(w_odd_arr, vl);
    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, vl);

    int count = 0;
    for (int br = 0; br + 3 < rows; br += 4) {
        for (int bc = 0; bc + 3 < cols; bc += 4) {
            vint32m2_t vacc = __riscv_vmv_v_x_i32m2(0, vl);
            for (int r = 0; r < 4; ++r) {
                const int32_t *row_ptr = (const int32_t *)(matrix + (br + r) * cols + bc);
                vint32m2_t vrow = __riscv_vle32_v_i32m2(row_ptr, vl);
                vint32m2_t w = (r & 1) ? w_odd : w_even;
                vint32m2_t vmul = __riscv_vmul_vv_i32m2(vrow, w, vl);
                vacc = __riscv_vadd_vv_i32m2(vacc, vmul, vl);
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m2_i32m1(vacc, vzero1, vl);
            int sum = __riscv_vmv_x_s_i32m1_i32(vred);
            if (sum == target_sum) ++count;
        }
    }
    return count;
}
