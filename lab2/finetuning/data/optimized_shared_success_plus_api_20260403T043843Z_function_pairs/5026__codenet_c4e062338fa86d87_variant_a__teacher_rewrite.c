/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5026
 * Dataset record id: teacher::codenet_c4e062338fa86d87_variant_a::grounded_direct_v1
 * sample_id: codenet_c4e062338fa86d87_variant_a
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
int sieve_from_strided_values(const int *values,
                              int n,
                              int step,
                              int max_value,
                              unsigned char *candidate_flags,
                              int *selected_values,
                              int max_selected,
                              int *removed_sum) {
    if (!values || !candidate_flags || n <= 0 || max_value < 2) {
        if (removed_sum) {
            *removed_sum = 0;
        }
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }
    if (max_selected < 0) {
        max_selected = 0;
    }

    int i = 0;
    while (i <= max_value) {
        candidate_flags[i] = 0;
        ++i;
    }

    int idx = 0;
    while (idx < n) {
        int v = values[idx];
        if (v >= 2 && v <= max_value) {
            candidate_flags[v] = 1;
        }
        idx += step;
    }

    int stored = 0;
    int removed = 0;
    i = 2;
    while (i <= max_value) {
        if (candidate_flags[i]) {
            if (selected_values && stored < max_selected) {
                selected_values[stored] = i;
            }
            if (stored < max_selected) {
                ++stored;
            }

            int del = i;
            while (del <= max_value) {
                if (candidate_flags[del]) {
                    candidate_flags[del] = 0;
                    removed += del;
                }
                del += i;
            }
        }
        ++i;
    }

    if (removed_sum) {
        *removed_sum = removed;
    }
    return stored;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_from_strided_values(const int *values, int n, int step, int max_value,
                              unsigned char *candidate_flags, int *selected_values,
                              int max_selected, int *removed_sum) {
    if (!values || !candidate_flags || n <= 0 || max_value < 2) {
        if (removed_sum) {
            *removed_sum = 0;
        }
        return 0;
    }

    if (step <= 0) {
        step = 1;
    }
    if (max_selected < 0) {
        max_selected = 0;
    }

    size_t len = (size_t)max_value + 1u;
    for (size_t i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e8m8(len - i);
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(candidate_flags + i), vz, vl);
        i += vl;
    }

    {
        int count = 1 + (n - 1) / step;
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t vs = __riscv_vlse32_v_i32m1(values + (ptrdiff_t)i * (ptrdiff_t)step, byte_stride, vl);
            vbool32_t ge2 = __riscv_vmsge_vx_i32m1_b32(vs, 2, vl);
            vbool32_t le_max = __riscv_vmsle_vx_i32m1_b32(vs, max_value, vl);
            vbool32_t in_range = __riscv_vmand_mm_b32(ge2, le_max, vl);

            vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(vs);
            vuint8mf4_t ones = __riscv_vmv_v_x_u8mf4(1, vl);
            __riscv_vsuxei32_v_u8mf4_m(in_range, (uint8_t *)candidate_flags, idx, ones, vl);

            i += (int)vl;
        }
    }

    int stored = 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t v_removed = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 2; i <= max_value; ++i) {
        if (!candidate_flags[i]) {
            continue;
        }

        if (selected_values && stored < max_selected) {
            selected_values[stored] = i;
        }
        if (stored < max_selected) {
            ++stored;
        }

        for (int del = i; del <= max_value; ) {
            int remaining = (max_value - del) / i + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vuint8mf4_t vf = __riscv_vlse8_v_u8mf4((const uint8_t *)(candidate_flags + del), (ptrdiff_t)i, vl);
            vbool32_t m = __riscv_vmsne_vx_u8mf4_b32(vf, 0, vl);

            vuint8mf4_t vz = __riscv_vmv_v_x_u8mf4(0, vl);
            __riscv_vsse8_v_u8mf4_m(m, (uint8_t *)(candidate_flags + del), (ptrdiff_t)i, vz, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vpos = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, (uint32_t)i, vl), (uint32_t)del, vl);
            vbool32_t m_not = __riscv_vmnot_m_b32(m, vl);
            vuint32m1_t vadd = __riscv_vmerge_vxm_u32m1(vpos, 0, m_not, vl);
            v_removed = __riscv_vadd_vv_u32m1(v_removed, vadd, vl);

            del += i * (int)vl;
        }
    }

    vuint32m1_t v_init = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t v_sum = __riscv_vredsum_vs_u32m1_u32m1(v_removed, v_init, vlmax);
    int removed = (int)__riscv_vmv_x_s_u32m1_u32(v_sum);

    if (removed_sum) {
        *removed_sum = removed;
    }
    return stored;
}
