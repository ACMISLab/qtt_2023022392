/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6246
 * Dataset record id: teacher::codenet_c808ef29ff4ab3c9_variant_a::whitelist_strict_v1
 * sample_id: codenet_c808ef29ff4ab3c9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int suppress_stride_candidates(const int *values, int n, int stride, int gate, int *prefix_count, unsigned char *valid) {
    if (n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; ++i) {
        valid[i] = 1;
    }

    int selected = 0;
    for (int i = 0; i < n; ++i) {
        prefix_count[i] = (i > 0) ? prefix_count[i - 1] : 0;
        if (!valid[i]) continue;

        int vi = values[i];
        if (vi < gate) continue;

        ++selected;
        ++prefix_count[i];

        for (int k = i + stride; k < n; k += stride) {
            if (values[k] <= vi) {
                valid[k] = 0;
            }
        }
    }

    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int suppress_stride_candidates(const int *values, int n, int stride, int gate, int *prefix_count, unsigned char *valid)
{
    if (n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(void *)(valid + i), vone, vl);
        i += (int)vl;
    }

    int selected = 0;
    ptrdiff_t values_bstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t valid_bstride = (ptrdiff_t)stride;

    for (int i = 0; i < n; ++i) {
        prefix_count[i] = (i > 0) ? prefix_count[i - 1] : 0;
        if (!valid[i]) continue;

        int vi = values[i];
        if (vi < gate) continue;

        ++selected;
        ++prefix_count[i];

        int start = i + stride;
        if (start >= n) continue;

        int count = ((n - 1 - start) / stride) + 1;
        int done = 0;

        const int *values_start = values + start;
        uint8_t *valid_start = (uint8_t *)(void *)(valid + start);

        while (done < count) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(count - done));
            const int *vptr = values_start + (ptrdiff_t)done * (ptrdiff_t)stride;
            uint8_t *bptr = valid_start + (ptrdiff_t)done * valid_bstride;

            vint32m4_t v = __riscv_vlse32_v_i32m4(vptr, values_bstride, vl);
            vbool8_t m_le = __riscv_vmsle_vx_i32m4_b8(v, vi, vl);

            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vsse8_v_u8m1_m(m_le, bptr, valid_bstride, vzero, vl);

            done += (int)vl;
        }
    }

    return selected;
}
