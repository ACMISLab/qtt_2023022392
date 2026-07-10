/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0417
 * Dataset record id: teacher::codenet_096e260d01709df4_variant_a::grounded_direct_v1
 * sample_id: codenet_096e260d01709df4_variant_a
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
int stride_prefix_event_count(const int *x, int *prefix, int *event, int n, int stride, int gate) {
    if (!x || !prefix || !event || n <= 0 || stride <= 0) return 0;

    int run = 0;
    for (int i = 0; i < n; ++i) {
        int v = x[i * stride];
        if (v > gate) {
            run += v - gate;
        } else if (v < 0) {
            run += v;
        }
        prefix[i] = run;
    }

    int score = 0;
    event[0] = 0;
    for (int i = 1; i < n; ++i) {
        int delta = prefix[i] - prefix[i - 1];
        if (delta > 0 && (i % 3 != 0)) {
            event[i] = 1;
            score += delta;
        } else {
            event[i] = 0;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prefix_event_count(const int *x, int *prefix, int *event, int n, int stride, int gate)
{
    if (!x || !prefix || !event || n <= 0 || stride <= 0) {
        return 0;
    }

    int run = 0;
    const int *px = x;
    for (int i = 0; i < n; ++i) {
        int v = *px;
        if (v > gate) {
            run += v - gate;
        } else if (v < 0) {
            run += v;
        }
        prefix[i] = run;
        px += stride;
    }

    int score = 0;
    event[0] = 0;
    if (n <= 1) {
        return 0;
    }

    if (event == prefix) {
        for (int i = 1; i < n; ++i) {
            int delta = prefix[i] - prefix[i - 1];
            if (delta > 0 && (i % 3 != 0)) {
                event[i] = 1;
                score += delta;
            } else {
                event[i] = 0;
            }
        }
        return score;
    }

    int i = 1;
    while (i < n) {
        int remaining = n - i;
        size_t vl64 = __riscv_vsetvl_e64m1((size_t)remaining);
        __riscv_vsetvl_e32m1(vl64);
        size_t vl = vl64;

        vint32m1_t vcurr = __riscv_vle32_v_i32m1((const int32_t *)(prefix + i), vl);
        vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prefix + i - 1), vl);
        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vcurr, vprev, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vdelta, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vrem3 = __riscv_vremu_vx_u32m1(vidx, 3u, vl);
        vbool32_t m_mod0 = __riscv_vmseq_vx_u32m1_b32(vrem3, 0u, vl);
        vbool32_t m_not0 = __riscv_vmnot_m_b32(m_mod0, vl);
        vbool32_t m_evt = __riscv_vmand_mm_b32(m_pos, m_not0, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vevt = __riscv_vmv_v_x_i32m1(0, vl);
        vevt = __riscv_vadd_vv_i32m1_m(m_evt, vevt, vone, vl);
        __riscv_vse32_v_i32m1((int32_t *)(event + i), vevt, vl);

        vint32m1_t vsel = __riscv_vmv_v_x_i32m1(0, vl);
        vsel = __riscv_vadd_vv_i32m1_m(m_evt, vsel, vdelta, vl);

        __riscv_vsetvl_e64m1(vl64);
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl64);
        vint64m1_t red = __riscv_vwredsum_vs_i32m1_i64m1(vsel, z, vl64);
        score += (int)__riscv_vmv_x_s_i64m1_i64(red);

        i += (int)vl;
    }

    return score;
}
