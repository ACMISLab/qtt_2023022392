/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3351
 * Dataset record id: teacher::codenet_7f9d00c380c9106d_variant_b::grounded_direct_v1
 * sample_id: codenet_7f9d00c380c9106d_variant_b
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
int count_dense_3x3_windows(const int *matrix, int rows, int cols, int threshold) {
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int count = 0;
    for (int r = 1; r < rows - 1; ++r) {
        const int *up = matrix + (r - 1) * cols;
        const int *mid = matrix + r * cols;
        const int *down = matrix + (r + 1) * cols;

        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            sum += up[c - 1] + up[c] + up[c + 1];
            sum += mid[c - 1] + mid[c] + mid[c + 1];
            sum += down[c - 1] + down[c] + down[c + 1];

            if (sum >= threshold) {
                count++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_dense_3x3_windows(const int *matrix, int rows, int cols, int threshold)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int count = 0;
    const int interior_cols = cols - 2;

    for (int r = 1; r < rows - 1; ++r) {
        const int *up = matrix + (r - 1) * cols;
        const int *mid = matrix + r * cols;
        const int *down = matrix + (r + 1) * cols;

        int c = 1;
        int remaining = interior_cols;
        size_t vl_acc = 0;
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, 1);
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            if (vl_acc == 0) {
                vl_acc = vl;
                vcnt = __riscv_vmv_v_x_i32m1(0, vl_acc);
            }

            vint32m1_t u0 = __riscv_vle32_v_i32m1((const int32_t *)(up + c - 1), vl);
            vint32m1_t u1 = __riscv_vle32_v_i32m1((const int32_t *)(up + c), vl);
            vint32m1_t u2 = __riscv_vle32_v_i32m1((const int32_t *)(up + c + 1), vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1((const int32_t *)(down + c - 1), vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1((const int32_t *)(down + c), vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1((const int32_t *)(down + c + 1), vl);

            vint32m1_t s = __riscv_vadd_vv_i32m1(u0, u1, vl);
            s = __riscv_vadd_vv_i32m1(s, u2, vl);
            s = __riscv_vadd_vv_i32m1(s, m0, vl);
            s = __riscv_vadd_vv_i32m1(s, m1, vl);
            s = __riscv_vadd_vv_i32m1(s, m2, vl);
            s = __riscv_vadd_vv_i32m1(s, d0, vl);
            s = __riscv_vadd_vv_i32m1(s, d1, vl);
            s = __riscv_vadd_vv_i32m1(s, d2, vl);
            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(s, threshold, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m_ge, vcnt, 1, vl);

            c += (int)vl;
            remaining -= (int)vl;
        }

        (void)__riscv_vsetvl_e32m1(vl_acc);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl_acc);
        int tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vred, 1);
        count += tmp;
    }

    return count;
}
