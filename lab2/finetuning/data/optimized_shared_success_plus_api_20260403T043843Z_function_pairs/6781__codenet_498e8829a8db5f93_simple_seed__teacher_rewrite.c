/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6781
 * Dataset record id: teacher::codenet_498e8829a8db5f93_simple_seed::grounded_direct_v1
 * sample_id: codenet_498e8829a8db5f93_simple_seed
 * split: val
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
void move_nonzero_up_column(int h, int stride, int *restrict col) {
    for (int i = 1; i < h; ++i) {
        if (col[i * stride] != 0) {
            int now = i;
            while (now > 0 && col[(now - 1) * stride] == 0) {
                int idx_now = now * stride;
                int idx_prev = (now - 1) * stride;
                int tmp = col[idx_now];
                col[idx_now] = col[idx_prev];
                col[idx_prev] = tmp;
                --now;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_nonzero_up_column(int h, int stride, int *restrict col)
{
    if (h <= 1 || stride == 0) {
        return;
    }

    int32_t *col32 = (int32_t *)col;
    ptrdiff_t elem_stride = (ptrdiff_t)stride;
    ptrdiff_t byte_stride = elem_stride * (ptrdiff_t)sizeof(int32_t);

    int write = 0;

    for (int i = 0; i < h; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(h - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1(col32 + (ptrdiff_t)i * elem_stride, byte_stride, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        size_t cnt = (size_t)__riscv_vcpop_m_b32(m, vl);

        if (cnt != 0) {
            vint32m1_t vc = __riscv_vcompress_vm_i32m1(v, m, vl);
            size_t vlw = __riscv_vsetvl_e32m1(cnt);
            __riscv_vsse32_v_i32m1(col32 + (ptrdiff_t)write * elem_stride, byte_stride, vc, vlw);
            write += (int)cnt;
        }

        i += (int)vl;
    }

    for (int j = write; j < h; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(h - j));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(col32 + (ptrdiff_t)j * elem_stride, byte_stride, zeros, vl);
        j += (int)vl;
    }
}
