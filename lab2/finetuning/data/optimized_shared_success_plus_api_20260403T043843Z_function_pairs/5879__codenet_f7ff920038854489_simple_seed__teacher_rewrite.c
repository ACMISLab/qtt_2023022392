/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5879
 * Dataset record id: teacher::codenet_f7ff920038854489_simple_seed::grounded_direct_v1
 * sample_id: codenet_f7ff920038854489_simple_seed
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
void rakka(int h, int (*restrict b)[5]) {
    for (int j = 0; j < 5; ++j) {
        for (int i = h - 1; i > 0; --i) {
            if (b[i][j] == 0) {
                int idx = i - 1;
                while (idx >= 0 && b[idx][j] == 0) {
                    --idx;
                }
                if (idx >= 0) {
                    b[i][j] = b[idx][j];
                    b[idx][j] = 0;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rakka(int h, int (*restrict b)[5])
{
    if (h <= 1) {
        return;
    }

    const ptrdiff_t stride_bytes = -(ptrdiff_t)(5 * (int)sizeof(int32_t));

    for (int j = 0; j < 5; ++j) {
        int write = h - 1;
        int read = h - 1;

        while (read >= 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(read + 1));
            const int32_t *src = (const int32_t *)&b[read][j];
            vint32m1_t v = __riscv_vlse32_v_i32m1(src, stride_bytes, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t count = __riscv_vcpop_m_b32(nz, vl);

            if (count != 0) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, nz, vl);
                size_t vlw = __riscv_vsetvl_e32m1(count);
                int32_t *dst = (int32_t *)&b[write][j];
                __riscv_vsse32_v_i32m1(dst, stride_bytes, packed, vlw);
                write -= (int)count;
            }

            read -= (int)vl;
        }

        int k = write;
        while (k >= 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k + 1));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            int32_t *dst = (int32_t *)&b[k][j];
            __riscv_vsse32_v_i32m1(dst, stride_bytes, vz, vl);
            k -= (int)vl;
        }
    }
}
