/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3454
 * Dataset record id: teacher::codenet_82ff8c33c99572c8_simple_seed::grounded_direct_v1
 * sample_id: codenet_82ff8c33c99572c8_simple_seed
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
void compact_pazzle_column(int H, int W, int w, int *restrict pazzle, int *restrict tmp) {
    int len = 0;
    for (int i = 0; i < H; ++i) {
        tmp[i] = 0;
    }
    for (int h = H - 1; h >= 0; --h) {
        int v = pazzle[h * W + w];
        tmp[len] = (v != 0) ? v : tmp[len];
        len += (v != 0);
    }
    for (int h = H - 1; h >= 0; --h) {
        pazzle[h * W + w] = tmp[H - 1 - h];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_pazzle_column(int H, int W, int w, int *restrict pazzle, int *restrict tmp)
{
    int i = 0;
    while (i < H) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(H - i));
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(tmp + i), z, vl);
        i += (int)vl;
    }

    if (H <= 0) {
        return;
    }

    const ptrdiff_t stride_bytes = -(ptrdiff_t)W * (ptrdiff_t)sizeof(int32_t);

    int len = 0;
    for (int h = H - 1; h >= 0; ) {
        size_t avl = (size_t)(h + 1);
        size_t vl = __riscv_vsetvl_e32m1(avl);

        const int32_t *base = (const int32_t *)(pazzle + (ptrdiff_t)h * (ptrdiff_t)W + w);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        size_t k = __riscv_vcpop_m_b32(m_nz, vl);

        if (k != 0) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m_nz, vl);
            __riscv_vse32_v_i32m1((int32_t *)(tmp + len), packed, k);
            len += (int)k;
        }

        h -= (int)vl;
    }

    int out = 0;
    for (int h = H - 1; h >= 0; ) {
        size_t avl = (size_t)(h + 1);
        size_t vl = __riscv_vsetvl_e32m1(avl);

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + out), vl);
        int32_t *dst = (int32_t *)(pazzle + (ptrdiff_t)h * (ptrdiff_t)W + w);
        __riscv_vsse32_v_i32m1(dst, stride_bytes, v, vl);

        h -= (int)vl;
        out += (int)vl;
    }
}
