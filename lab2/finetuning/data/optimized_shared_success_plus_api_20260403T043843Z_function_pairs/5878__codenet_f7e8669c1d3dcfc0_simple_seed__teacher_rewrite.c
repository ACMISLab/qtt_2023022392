/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5878
 * Dataset record id: teacher::codenet_f7e8669c1d3dcfc0_simple_seed::grounded_direct_v1
 * sample_id: codenet_f7e8669c1d3dcfc0_simple_seed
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
void shift_nonzero_up_in_column(int *restrict a, int n, int cols, int i) {
    int j = 0;
    while (j < n) {
        int idx_j = j * cols + i;
        if (a[idx_j] == 0) {
            int k = j;
            while (k < n && a[k * cols + i] == 0) {
                ++k;
            }
            if (k < n) {
                a[idx_j] = a[k * cols + i];
                a[k * cols + i] = 0;
            }
        }
        ++j;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shift_nonzero_up_in_column(int *restrict a, int n, int cols, int i)
{
    if (n <= 0) {
        return;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
    int write = 0;
    int j = 0;
    while (j < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        const int32_t *src = (const int32_t *)(a + j * cols + i);
        vint32m1_t v = __riscv_vlse32_v_i32m1(src, stride_bytes, vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        size_t count = __riscv_vcpop_m_b32(nz, vl);

        if (count != 0) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, nz, vl);
            size_t vlw = __riscv_vsetvl_e32m1(count);
            int32_t *dst = (int32_t *)(a + write * cols + i);
            __riscv_vsse32_v_i32m1(dst, stride_bytes, packed, vlw);
            write += (int)count;
        }

        j += (int)vl;
    }

    int k = write;
    while (k < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        int32_t *dst = (int32_t *)(a + k * cols + i);
        __riscv_vsse32_v_i32m1(dst, stride_bytes, vz, vl);
        k += (int)vl;
    }
}
