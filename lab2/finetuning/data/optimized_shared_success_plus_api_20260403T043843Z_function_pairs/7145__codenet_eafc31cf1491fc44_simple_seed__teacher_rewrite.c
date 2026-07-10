/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7145
 * Dataset record id: teacher::codenet_eafc31cf1491fc44_simple_seed::grounded_direct_v1
 * sample_id: codenet_eafc31cf1491fc44_simple_seed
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
void backfill_zero_from_above(int cols, int *restrict d, int j, int i) {
    if (d[j * cols + i] == 0) {
        int k = j - 1;
        while (k >= 0 && d[k * cols + i] == 0) {
            --k;
        }
        if (k >= 0) {
            d[j * cols + i] = d[k * cols + i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void backfill_zero_from_above(int cols, int *restrict d, int j, int i)
{
    int32_t *cell = (int32_t *)(d + (ptrdiff_t)j * (ptrdiff_t)cols + i);
    if (*cell != 0) {
        return;
    }

    int k = j - 1;
    if (k < 0) return;

    const ptrdiff_t stride_elems = -(ptrdiff_t)cols;
    const ptrdiff_t byte_stride = stride_elems * (ptrdiff_t)sizeof(int32_t);

    const int32_t *base = (const int32_t *)(d + (ptrdiff_t)k * (ptrdiff_t)cols + i);
    size_t remaining = (size_t)(k + 1);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

        long pos = __riscv_vfirst_m_b32(mnz, vl);
        if (pos >= 0) {
            const int32_t *found = base + (ptrdiff_t)pos * stride_elems;
            *cell = *found;
            return;
        }

        base += (ptrdiff_t)vl * stride_elems;
        remaining -= vl;
    }
}
