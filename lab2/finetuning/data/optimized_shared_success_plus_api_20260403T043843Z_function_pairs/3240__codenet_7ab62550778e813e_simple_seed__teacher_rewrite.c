/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3240
 * Dataset record id: teacher::codenet_7ab62550778e813e_simple_seed::grounded_direct_v1
 * sample_id: codenet_7ab62550778e813e_simple_seed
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
void tsumeru_1(int h, int w, int c, int *restrict s) {
    int write = h - 1;
    for (int read = h - 1; read >= 0; --read) {
        int v = s[read * w + c];
        if (v != 0) {
            s[write * w + c] = v;
            --write;
        }
    }
    for (int i = write; i >= 0; --i) {
        s[i * w + c] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tsumeru_1(int h, int w, int c, int *restrict s)
{
    int write = h - 1;
    ptrdiff_t byte_stride = (ptrdiff_t)w * (ptrdiff_t)sizeof(int32_t);

    for (int read = h - 1; read >= 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(read + 1));
        const int32_t *base = (const int32_t *)(s + (ptrdiff_t)read * (ptrdiff_t)w + c);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, -byte_stride, vl);

        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        size_t k = __riscv_vcpop_m_b32(nz, vl);
        if (k) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, nz, vl);
            __riscv_vsse32_v_i32m1(
                (int32_t *)(s + (ptrdiff_t)write * (ptrdiff_t)w + c), -byte_stride, packed, k);
            write -= (int)k;
        }

        read -= (int)vl;
    }

    for (int r = write; r >= 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(r + 1));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(
            (int32_t *)(s + (ptrdiff_t)r * (ptrdiff_t)w + c), -byte_stride, zeros, vl);
        r -= (int)vl;
    }
}
