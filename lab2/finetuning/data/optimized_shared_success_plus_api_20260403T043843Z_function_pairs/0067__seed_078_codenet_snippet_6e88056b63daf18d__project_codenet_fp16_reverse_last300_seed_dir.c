/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0067
 * Dataset record id: seed_078_codenet_snippet_6e88056b63daf18d
 * sample_id: seed_078_codenet_snippet_6e88056b63daf18d
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
int seed_fn_078_codenet_snip(
    int n,
    const _Float16 *restrict a,
    float *restrict minVal,
    int m,
    float inf)
{
    for (int i = 0; i < n; ++i) {
        float x = (float)a[i];
        int lo = 0;
        int hi = m;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (minVal[mid] <= x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < m) {
            minVal[lo] = x;
        }
    }

    for (int i = m - 1; i >= 0; --i) {
        if (minVal[i] != inf) {
            return i;
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_078_codenet_snip(
    int n,
    const _Float16 *restrict a,
    float *restrict minVal,
    int m,
    float inf)
{
    for (int i = 0; i < n; ++i) {
        float x = (float)a[i];
        int lo = 0;
        int hi = m;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (minVal[mid] <= x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < m) {
            minVal[lo] = x;
        }
    }

    int i_end = m;
    while (i_end > 0) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)i_end);
        int start = i_end - (int)vl;

        vfloat32m4_t v = __riscv_vle32_v_f32m4(minVal + start, vl);

        // Reverse the chunk so vfirst finds the first match from the end.
        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vuint32m4_t last = __riscv_vmv_v_x_u32m4((unsigned)(vl - 1), vl);
        vuint32m4_t rev = __riscv_vsub_vv_u32m4(last, vid, vl);
        vfloat32m4_t vr = __riscv_vrgather_vv_f32m4(v, rev, vl);

        vbool8_t meq = __riscv_vmfeq_vf_f32m4_b8(vr, inf, vl);
        vbool8_t mne = __riscv_vmnot_m_b8(meq, vl);
        long first = __riscv_vfirst_m_b8(mne, vl);
        if (first >= 0) {
            return (i_end - 1) - (int)first;
        }

        i_end = start;
    }
    return 0;
}
