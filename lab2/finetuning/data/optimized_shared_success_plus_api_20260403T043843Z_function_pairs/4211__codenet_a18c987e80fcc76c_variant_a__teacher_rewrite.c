/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4211
 * Dataset record id: teacher::codenet_a18c987e80fcc76c_variant_a::grounded_direct_v1
 * sample_id: codenet_a18c987e80fcc76c_variant_a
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
int compact_strided_levels(const int *src, int count, int stride, int max_level, int *out)
{
    int i;
    int level;
    int updates = 0;

    if (src == 0 || out == 0 || count <= 0 || stride <= 0 || max_level <= 0) {
        return 0;
    }

    for (i = 0; i < count; ++i) {
        out[i] = 0;
    }

    for (level = 1; level <= max_level; ++level) {
        int active = 0;

        for (i = 0; i < count; ++i) {
            int v = src[i * stride];
            if (v < 0) {
                v = 0;
            } else if (v > max_level) {
                v = max_level;
            }
            if (v >= level) {
                ++active;
            }
        }

        if (active > count) {
            active = count;
        }

        for (i = count - active; i < count; ++i) {
            if (i >= 0 && out[i] < level) {
                out[i] = level;
                ++updates;
            }
        }
    }

    for (i = 1; i < count; ++i) {
        if (out[i] < out[i - 1]) {
            out[i] = out[i - 1];
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_strided_levels(const int *src, int count, int stride, int max_level, int *out)
{
    int i;
    int level;
    int updates = 0;

    if (src == 0 || out == 0 || count <= 0 || stride <= 0 || max_level <= 0) {
        return 0;
    }

    for (i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vz, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (level = 1; level <= max_level; ++level) {
        int active = 0;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int vec_count = (int)((count / (int)vlmax) * (int)vlmax);
        for (i = 0; i < vec_count; i += (int)vlmax) {
            const size_t vl = vlmax;
            vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(src + i * stride), byte_stride, vl);

            vbool32_t mask_neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
            vs = __riscv_vmerge_vxm_i32m1(vs, 0, mask_neg, vl);
            vbool32_t mask_gt = __riscv_vmsgt_vx_i32m1_b32(vs, max_level, vl);
            vs = __riscv_vmerge_vxm_i32m1(vs, max_level, mask_gt, vl);

            vbool32_t mask_ge = __riscv_vmsge_vx_i32m1_b32(vs, level, vl);
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
            vcnt = __riscv_vmerge_vxm_i32m1(vcnt, 1, mask_ge, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
        }

        {
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t tmp = 0;
            __riscv_vse32_v_i32m1(&tmp, vred, 1);
            active = (int)tmp;
        }

        for (i = vec_count; i < count; ++i) {
            int v = src[i * stride];
            if (v < 0) {
                v = 0;
            } else if (v > max_level) {
                v = max_level;
            }
            if (v >= level) {
                ++active;
            }
        }

        if (active > count) {
            active = count;
        }

        i = count - active;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t vlevel = __riscv_vmv_v_x_i32m1(level, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + i), vlevel, vl);
            i += (int)vl;
        }
        updates += active;
    }

    for (i = 1; i < count; ++i) {
        if (out[i] < out[i - 1]) {
            out[i] = out[i - 1];
        }
    }

    return updates;
}
