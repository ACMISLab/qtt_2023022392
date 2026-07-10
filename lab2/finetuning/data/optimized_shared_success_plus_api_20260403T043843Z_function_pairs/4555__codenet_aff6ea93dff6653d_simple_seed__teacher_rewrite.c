/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4555
 * Dataset record id: teacher::codenet_aff6ea93dff6653d_simple_seed::grounded_direct_v1
 * sample_id: codenet_aff6ea93dff6653d_simple_seed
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
void move_nonzero_down_column(int n, int cols, int i, int *restrict data) {
    int write = n - 1;
    for (int read = n - 1; read >= 0; --read) {
        int ridx = read * cols + i;
        int v = data[ridx];
        if (v != 0) {
            int widx = write * cols + i;
            data[ridx] = 0;
            data[widx] = v;
            --write;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_nonzero_down_column(int n, int cols, int i, int *restrict data)
{
    int write = n - 1;
    ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);

    for (int end = n; end > 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)end);
        int start = end - (int)vl;

        int32_t *src = (int32_t *)data + (ptrdiff_t)start * (ptrdiff_t)cols + (ptrdiff_t)i;

        vint32m1_t vcol = __riscv_vlse32_v_i32m1((const int32_t *)src, stride, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vcol, 0, vl);
        size_t count = __riscv_vcpop_m_b32(m_nz, vl);

        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(src, stride, vz, vl);

        if (count) {
            vint32m1_t vp = __riscv_vcompress_vm_i32m1(vcol, m_nz, vl);
            size_t wvl = __riscv_vsetvl_e32m1(count);
            int dest_start = write - (int)count + 1;
            int32_t *dst = (int32_t *)data + (ptrdiff_t)dest_start * (ptrdiff_t)cols + (ptrdiff_t)i;
            __riscv_vsse32_v_i32m1(dst, stride, vp, wvl);

            write -= (int)count;
        }

        end = start;
    }
}
