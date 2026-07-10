/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5561
 * Dataset record id: teacher::codenet_de118babc5c23f14_simple_seed::grounded_direct_v1
 * sample_id: codenet_de118babc5c23f14_simple_seed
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
void compact_nonzero_columns5(int n, int (*restrict m)[5]) {
    for (int j = 0; j < 5; ++j) {
        int down = 0;
        int now = 0;
        while (now < n) {
            int v = m[now][j];
            if (v != 0) {
                m[down][j] = v;
                if (down < now) {
                    m[now][j] = 0;
                }
                ++down;
            }
            ++now;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_nonzero_columns5(int n, int (*restrict m)[5]) {
    if (n <= 0) {
        return;
    }

    const ptrdiff_t stride = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int32_t);
    int32_t (*m32)[5] = (int32_t (*)[5])m;

    for (int j = 0; j < 5; ++j) {
        int down = 0;
        int now = 0;
        while (now < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - now));
            const int32_t *in = &m32[now][j];
            vint32m1_t v = __riscv_vlse32_v_i32m1(in, stride, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t k = __riscv_vcpop_m_b32(nz, vl);
            if (k) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, nz, vl);
                int32_t *out = &m32[down][j];
                __riscv_vsse32_v_i32m1(out, stride, packed, k);
                down += (int)k;
            }
            now += (int)vl;
        }

        int zero_rows = n - down;
        while (zero_rows > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)zero_rows);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            int32_t *out = &m32[down][j];
            __riscv_vsse32_v_i32m1(out, stride, vzero, vl);
            down += (int)vl;
            zero_rows -= (int)vl;
        }
    }
}
