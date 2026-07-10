/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3259
 * Dataset record id: teacher::codenet_7b4d8e43678aca56_variant_a::grounded_direct_v1
 * sample_id: codenet_7b4d8e43678aca56_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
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
float attenuate_and_reduce(float *data, unsigned char *active, int n, float floor_value) {
    if (n <= 0) {
        return 0.0f;
    }

    for (int i = 1; (i + 1) * (i + 1) < n; ++i) {
        if (active[i]) {
            int step = i + 1;
            float influence = data[i] * 0.15f;
            for (int idx = step * 2; idx < n; idx += step) {
                if (!active[idx]) {
                    continue;
                }
                float updated = data[idx] - influence;
                if (updated <= floor_value) {
                    data[idx] = floor_value;
                    active[idx] = 0;
                } else {
                    data[idx] = updated;
                }
            }
        }
    }

    float sum = 0.0f;
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (active[i]) {
            sum += data[i];
            ++kept;
        }
    }

    return kept > 0 ? sum / (float)kept : 0.0f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float attenuate_and_reduce(float *data, unsigned char *active, int n, float floor_value)
{
    if (n <= 0) {
        return 0.0f;
    }

    for (int i = 1; (i + 1) * (i + 1) < n; ++i) {
        if (active[i]) {
            int step = i + 1;
            float influence = data[i] * 0.15f;
            for (int idx = step * 2; idx < n; idx += step) {
                if (!active[idx]) {
                    continue;
                }
                float updated = data[idx] - influence;
                if (updated <= floor_value) {
                    data[idx] = floor_value;
                    active[idx] = 0;
                } else {
                    data[idx] = updated;
                }
            }
        }
    }

    size_t vl = __riscv_vsetvl_e32m4((size_t)n);
    vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    long kept = 0;

    vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
    for (int i = 0; i < n; i += (int)vl) {
        size_t remaining = (size_t)(n - i);
        vbool8_t m_valid = __riscv_vmsltu_vx_u32m4_b8(vid, remaining, vl);

        vuint8m1_t vact = __riscv_vle8_v_u8m1_m(m_valid, (const uint8_t *)(active + i), vl);
        vbool8_t m_act = __riscv_vmsne_vx_u8m1_b8(vact, 0, vl);
        vbool8_t m = __riscv_vmand_mm_b8(m_valid, m_act, vl);

        vfloat32m4_t vdata = __riscv_vle32_v_f32m4_m(m_valid, data + i, vl);
        vsum = __riscv_vfadd_vv_f32m4_m(m, vsum, vdata, vl);
        kept += (long)__riscv_vcpop_m_b8(m, vl);
    }

    if (kept <= 0) {
        return 0.0f;
    }

    float reduced_lane[1];
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m4_f32m1(vsum, __riscv_vfmv_v_f_f32m1(0.0f, 1), vl);
    __riscv_vse32_v_f32m1(reduced_lane, vred, 1);
    return reduced_lane[0] / (float)kept;
}
