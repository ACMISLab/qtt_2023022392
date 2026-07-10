/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7077
 * Dataset record id: teacher::codenet_c3959759b76ad27e_variant_a::grounded_direct_v1
 * sample_id: codenet_c3959759b76ad27e_variant_a
 * split: val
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
void gravity_histogram_rebuild(const int *values, int len, int max_level, int *rebuilt, int *column_totals)
{
    int i;
    int j;

    if (len <= 0 || max_level <= 0) {
        return;
    }

    for (j = 0; j < max_level; ++j) {
        column_totals[j] = 0;
    }

    for (i = 0; i < len; ++i) {
        int v = values[i];
        if (v < 0) {
            v = 0;
        } else if (v > max_level) {
            v = max_level;
        }

        for (j = 0; j < v; ++j) {
            column_totals[j] += 1;
        }
    }

    for (i = 0; i < len; ++i) {
        rebuilt[i] = 0;
    }

    for (j = 0; j < max_level; ++j) {
        int start = len - column_totals[j];
        if (start < 0) {
            start = 0;
        }

        for (i = start; i < len; ++i) {
            rebuilt[i] += 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void gravity_histogram_rebuild(const int *values, int len, int max_level, int *rebuilt, int *column_totals)
{
    int i, j;

    if (len <= 0 || max_level <= 0) {
        return;
    }

    for (j = 0; j < max_level;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_level - j));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(column_totals + j), vz, vl);
        j += (int)vl;
    }

    for (i = 0; i < len; ++i) {
        int v = values[i];
        if (v < 0) {
            v = 0;
        } else if (v > max_level) {
            v = max_level;
        }

        for (j = 0; j < v; ++j) {
            column_totals[j] += 1;
        }
    }

    for (i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(rebuilt + i), vz, vl);
        i += (int)vl;
    }

    for (j = 0; j < max_level; ++j) {
        int start = len - column_totals[j];
        if (start < 0) {
            start = 0;
        }

        for (i = start; i < len;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t vr = __riscv_vle32_v_i32m1((const int32_t *)(rebuilt + i), vl);
            vr = __riscv_vadd_vx_i32m1(vr, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(rebuilt + i), vr, vl);
            i += (int)vl;
        }
    }
}
