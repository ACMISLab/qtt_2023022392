/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5178
 * Dataset record id: teacher::codenet_ccfecdff3ed83780_simple_seed::grounded_direct_v1
 * sample_id: codenet_ccfecdff3ed83780_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
float f(const float *a, int n){
    if(n <= 0) return 0.0f;
    float v0 = a[0];
    float ax0 = v0 < 0.0f ? -v0 : v0;
    float mn = v0 / (ax0 + 1e-6f);
    float mark = v0;
    for(int i = 1; i < n; ++i){
        float v = *(a + i);
        float ax = v < 0.0f ? -v : v;
        float tmp = v / (ax + 1e-6f);
        int take = tmp < mn;
        mn = take ? tmp : mn;
        mark = take ? v : mark;
    }
    return mark;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float f(const float *a, int n)
{
    if (n <= 0) return 0.0f;

    float v0 = a[0];
    float ax0 = v0 < 0.0f ? -v0 : v0;
    float mn = v0 / (ax0 + 1e-6f);
    float mark = v0;

    if (n == 1) return mark;

    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - 1));
    size_t vlmax = vl;

    vfloat32m1_t vmin = __riscv_vfmv_v_f_f32m1(mn, vlmax);
    vfloat32m1_t vmark = __riscv_vfmv_v_f_f32m1(mark, vlmax);
    vuint32m1_t vidx_min = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (int i = 1; i < n; i += (int)vl) {
        vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t v = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(v, vl);
        vfloat32m1_t vden = __riscv_vfadd_vf_f32m1(vabs, 1e-6f, vl);
        vfloat32m1_t vtmp = __riscv_vfdiv_vv_f32m1(v, vden, vl);

        vbool32_t m_take = __riscv_vmflt_vv_f32m1_b32(vtmp, vmin, vl);

        vmin = __riscv_vmerge_vvm_f32m1(vmin, vtmp, m_take, vl);
        vmark = __riscv_vmerge_vvm_f32m1(vmark, v, m_take, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vidx_min = __riscv_vmerge_vvm_u32m1(vidx_min, vidx, m_take, vl);
    }

    float min_buf[vlmax];
    float mark_buf[vlmax];
    uint32_t idx_buf[vlmax];

    __riscv_vse32_v_f32m1(min_buf, vmin, vlmax);
    __riscv_vse32_v_f32m1(mark_buf, vmark, vlmax);
    __riscv_vse32_v_u32m1(idx_buf, vidx_min, vlmax);

    float best_mn = mn;
    float best_mark = mark;
    uint32_t best_idx = 0;

    for (size_t lane = 0; lane < vlmax; ++lane) {
        float lm = min_buf[lane];
        uint32_t li = idx_buf[lane];
        if (lm < best_mn || (lm == best_mn && li < best_idx)) {
            best_mn = lm;
            best_mark = mark_buf[lane];
            best_idx = li;
        }
    }

    (void)best_mn;
    return best_mark;
}
