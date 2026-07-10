/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6993
 * Dataset record id: teacher::codenet_a109ab186da749e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_a109ab186da749e5_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void mark_stride_flags(int *cum, int n, int stride) {
    int step = stride > 1 ? stride : 2;
    for (int i = 0; i < n; ++i) {
        int is_multiple = (i >= step + step) && (i % step == 0);
        cum[i] = is_multiple ? 0 : 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_stride_flags(int *cum, int n, int stride)
{
    int step = (stride > 1) ? stride : 2;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t ones = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(cum + i), ones, vl);
        i += (int)vl;
    }

    {
        int start = step + step;
        if (start >= n) {
            return;
        }

        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
        int remaining = n - start;
        int count = (remaining + step - 1) / step;

        for (int k = 0; k < count; ) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(count - k));
            vint32m8_t zeros = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vsse32_v_i32m8((int32_t *)(cum + start + k * step), byte_stride, zeros, vl);
            k += (int)vl;
        }
    }
}
