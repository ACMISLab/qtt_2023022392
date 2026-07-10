/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3106
 * Dataset record id: teacher::codenet_7513be9d26ed2da2_simple_seed::grounded_direct_v1
 * sample_id: codenet_7513be9d26ed2da2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void apply_move_to_column(int n, int cols, int j, int *restrict a, const int *restrict move, int *restrict move_size) {
    for (int i = 0; i < n; ++i) {
        a[i * cols + j] = 0;
    }
    for (int i = n - 1; i >= 0; --i) {
        if (*move_size > 0) {
            a[i * cols + j] = move[*move_size - 1];
            --(*move_size);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_move_to_column(int n, int cols, int j, int *restrict a, const int *restrict move, int *restrict move_size)
{
    if (n <= 0) {
        return;
    }

    if (cols == 1 && j == 0) {
        int m = *move_size;

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1((int32_t)0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(a + i), vz, vl);
            i += (int)vl;
        }

        if (m > 0) {
            int k = (m < n) ? m : n;
            int start = n - k;
            int move_start = m - k;

            for (int t = 0; t < k; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(k - t));
                vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(move + move_start + t), vl);
                __riscv_vse32_v_i32m1((int32_t *)(a + start + t), vm, vl);
                t += (int)vl;
            }

            *move_size = m - k;
        }

        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1((int32_t)0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(a + (ptrdiff_t)i * (ptrdiff_t)cols + j), byte_stride, vz, vl);
        i += (int)vl;
    }

    int m = *move_size;
    if (m > 0) {
        int k = (m < n) ? m : n;
        int start = n - k;
        int move_start = m - k;

        int t = 0;
        while (t < k) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - t));
            vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(move + move_start + t), vl);
            __riscv_vsse32_v_i32m1((int32_t *)(a + (ptrdiff_t)(start + t) * (ptrdiff_t)cols + j), byte_stride, vm, vl);
            t += (int)vl;
        }

        *move_size = m - k;
    }
}
