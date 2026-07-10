/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6064
 * Dataset record id: teacher::codenet_50beb1f2d5e46b23_simple_seed::whitelist_strict_v1
 * sample_id: codenet_50beb1f2d5e46b23_simple_seed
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
void drop(int h, int *restrict table) {
    for (int j = 0; j < 5; ++j) {
        int write = h - 1;
        for (int read = h - 1; read >= 0; --read) {
            int v = table[read * 5 + j];
            if (v != 0) {
                table[write * 5 + j] = v;
                --write;
            }
        }
        for (; write >= 0; --write) {
            table[write * 5 + j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void drop(int h, int *restrict table)
{
    if (h <= 0) {
        return;
    }

    int32_t *t = (int32_t *)table;
    const ptrdiff_t stride_bytes = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int32_t);

    for (int col = 0; col < 5; ++col) {
        int write = h - 1;

        int remaining = h;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            int start = remaining - (int)vl;

            const int32_t *in = t + (size_t)start * (size_t)5 + (size_t)col;
            vint32m1_t v = __riscv_vlse32_v_i32m1(in, stride_bytes, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            size_t cnt = __riscv_vcpop_m_b32(m, vl);
            if (cnt) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m, vl);
                int out_start = write - (int)cnt + 1;
                int32_t *out = t + (size_t)out_start * (size_t)5 + (size_t)col;
                size_t vl2 = __riscv_vsetvl_e32m1(cnt);
                __riscv_vsse32_v_i32m1(out, stride_bytes, packed, vl2);
                write = out_start - 1;
            }

            remaining = start;
        }

        if (write >= 0) {
            for (int k = 0; k <= write;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(write + 1 - k));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                int32_t *out = t + (size_t)k * (size_t)5 + (size_t)col;
                __riscv_vsse32_v_i32m1(out, stride_bytes, vz, vl);
                k += (int)vl;
            }
        }
    }
}
