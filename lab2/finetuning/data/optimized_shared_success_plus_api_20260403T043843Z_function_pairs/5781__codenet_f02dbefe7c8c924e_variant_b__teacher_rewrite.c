/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5781
 * Dataset record id: teacher::codenet_f02dbefe7c8c924e_variant_b::grounded_direct_v1
 * sample_id: codenet_f02dbefe7c8c924e_variant_b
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
int count_target_2x2_neighborhoods(const int *matrix, int rows, int cols, int target) {
    int count = 0;
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    for (int r = 0; r <= rows - 2; ++r) {
        const int *row0 = matrix + r * cols;
        const int *row1 = row0 + cols;

        for (int c = 0; c <= cols - 2; ++c) {
            int neighborhood_sum = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
            if (neighborhood_sum == target) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_2x2_neighborhoods(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    const int limit_r = rows - 1;
    const int limit_c = cols - 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit_c);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcnt = vzero;

    int scalar_tail = 0;

    for (int r = 0; r < limit_r; ++r) {
        const int32_t *row0 = (const int32_t *)matrix + (size_t)r * (size_t)cols;
        const int32_t *row1 = row0 + cols;

        int c = 0;
        for (; c + (int)vlmax <= limit_c; c += (int)vlmax) {
            const size_t vl = vlmax;

            const vint32m1_t a0 = __riscv_vle32_v_i32m1(row0 + c, vl);
            const vint32m1_t a1 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            const vint32m1_t b0 = __riscv_vle32_v_i32m1(row1 + c, vl);
            const vint32m1_t b1 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

            const vint32m1_t sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a0, a1, vl),
                                                        __riscv_vadd_vv_i32m1(b0, b1, vl), vl);

            const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(sum, (int32_t)target, vl);
            const vint32m1_t v_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_eq, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, v_inc, vl);
        }

        for (; c < limit_c; ++c) {
            int s = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
            scalar_tail += (s == target);
        }
    }

    int32_t cnt_buf[vlmax];
    __riscv_vse32_v_i32m1(cnt_buf, vcnt, vlmax);

    int count = scalar_tail;
    for (size_t i = 0; i < vlmax; ++i) {
        count += (int)cnt_buf[i];
    }
    return count;
}
