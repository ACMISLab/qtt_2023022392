/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4275
 * Dataset record id: teacher::codenet_a446c1310a130837_variant_a::grounded_direct_v1
 * sample_id: codenet_a446c1310a130837_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int project_bead_columns_strided(const int *src, int len, int stride, int max_beads, int *dst) {
    int i, j;
    if (!src || !dst || len <= 0 || stride <= 0 || max_beads <= 0) return -1;

    for (i = 0; i < len; ++i) {
        dst[i] = 0;
    }

    for (j = 0; j < max_beads; ++j) {
        int occupied = 0;
        const int *p = src;

        for (i = 0; i < len; ++i, p += stride) {
            int v = *p;
            if (v < 0) v = 0;
            if (v > max_beads) v = max_beads;
            if (v > j) {
                occupied++;
            }
        }

        {
            int threshold = len - occupied;
            for (i = 0; i < len; ++i) {
                dst[i] += (i >= threshold);
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int project_bead_columns_strided(const int *src, int len, int stride, int max_beads, int *dst)
{
    if (!src || !dst || len <= 0 || stride <= 0 || max_beads <= 0) return -1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        __riscv_vse32_v_i32m1(dst + i, vzero, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int j = 0; j < max_beads; ++j) {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t vs = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

            vs = __riscv_vmax_vx_i32m1(vs, 0, vl);
            vs = __riscv_vmin_vx_i32m1(vs, max_beads, vl);

            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vs, j, vl);
            vacc = __riscv_vadd_vx_i32m1_m(mgt, vacc, 1, vl);
            i += (int)vl;
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int occupied = __riscv_vmv_x_s_i32m1_i32(vred);

        int threshold = len - occupied;
        if (threshold < 0) threshold = 0;
        if (threshold >= len) continue;

        for (int i = threshold; i < len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t vdst = __riscv_vle32_v_i32m1(dst + i, vl);
                vdst = __riscv_vadd_vx_i32m1(vdst, 1, vl);
            __riscv_vse32_v_i32m1(dst + i, vdst, vl);
            i += (int)vl;
        }
    }
    return 0;
}
