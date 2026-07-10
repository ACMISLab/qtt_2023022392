/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1537
 * Dataset record id: teacher::codenet_36ccfa947c2035f9_simple_seed::grounded_direct_v1
 * sample_id: codenet_36ccfa947c2035f9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void drop(int H, int a[restrict][5]) {
    for (int i = H - 1; i >= 1; --i) {
        for (int j = 0; j < 5; ++j) {
            if (a[i][j] == 0) {
                int found = 0;
                int src = 0;
                for (int i2 = i - 1; i2 >= 0; --i2) {
                    int take = (!found && a[i2][j] != 0);
                    src = take ? i2 : src;
                    found = found || take;
                }
                if (found) {
                    a[i][j] = a[src][j];
                    a[src][j] = 0;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void drop(int H, int a[restrict][5])
{
    if (H <= 1) {
        return;
    }

    ptrdiff_t stride = -(ptrdiff_t)(5 * (int)sizeof(int));

    for (int j = 0; j < 5; ++j) {
        int write = H - 1;
        int read = H - 1;

        while (read >= 0) {
            size_t avl = (size_t)(read + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);

            const int32_t *base = (const int32_t *)&a[read][j];
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t count = __riscv_vcpop_m_b32(nz, vl);

            if (count) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, nz, vl);
                int32_t *dst = (int32_t *)&a[write][j];
                __riscv_vsse32_v_i32m1(dst, stride, packed, count);
                write -= (int)count;
            }

            read -= (int)vl;
        }

        for (int r = write; r >= 0; ) {
            size_t avl = (size_t)(r + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            int32_t *dst = (int32_t *)&a[r][j];
            __riscv_vsse32_v_i32m1(dst, stride, z, vl);
            r -= (int)vl;
        }
    }
}
