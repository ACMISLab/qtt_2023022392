/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0222
 * Dataset record id: seed_240_codenet_snippet_4ee7ba95a1ceb414
 * sample_id: seed_240_codenet_snippet_4ee7ba95a1ceb414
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
float seed_fn_240_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, const int *restrict visit, int n, int x, float sum) {
    int false_count = 0;
    for (int i = 1; i <= n; ++i) {
        if (!visit[i]) {
            false_count++;
        }
    }
    float ans = 0.0f;
    if (false_count == 1) {
        ans += sum;
    } else {
        for (int i = 1; i <= n; ++i) {
            if (!visit[i]) {
                float xi = (float)px[i];
                float yi = (float)py[i];
                float xx = (float)px[x];
                float yx = (float)py[x];
                float dx = xi - xx;
                float dy = yi - yx;
                float c = sum + __builtin_sqrtf(dx * dx + dy * dy);
                ans += c;
            }
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_240_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, const int *restrict visit, int n, int x, float sum) {
    int false_count = 0;
    for (int i = 1; i <= n; ++i) {
        if (!visit[i]) {
            false_count++;
        }
    }

    if (false_count == 1) {
        return sum;
    }

    float ans = 0.0f;
    const float xx = (float)px[x];
    const float yx = (float)py[x];

    const _Float16 *px1 = px + 1;
    const _Float16 *py1 = py + 1;
    const int *visit1 = visit + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int idx = 0; idx < n;) {
        size_t vl16 = __riscv_vsetvl_e16mf2((size_t)(n - idx));
        vfloat16mf2_t xh = __riscv_vle16_v_f16mf2(px1 + idx, vl16);
        vfloat16mf2_t yh = __riscv_vle16_v_f16mf2(py1 + idx, vl16);
        vfloat32m1_t xi = __riscv_vfwcvt_f_f_v_f32m1(xh, vl16);
        vfloat32m1_t yi = __riscv_vfwcvt_f_f_v_f32m1(yh, vl16);

        size_t vl = __riscv_vsetvl_e32m1(vl16);
        vint32m1_t vvis = __riscv_vle32_v_i32m1(visit1 + idx, vl);
        vbool32_t unvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);

        vfloat32m1_t dx = __riscv_vfsub_vf_f32m1(xi, xx, vl);
        vfloat32m1_t dy = __riscv_vfsub_vf_f32m1(yi, yx, vl);
        vfloat32m1_t dx2 = __riscv_vfmul_vv_f32m1(dx, dx, vl);
        vfloat32m1_t dy2 = __riscv_vfmul_vv_f32m1(dy, dy, vl);
        vfloat32m1_t d2 = __riscv_vfadd_vv_f32m1(dx2, dy2, vl);
        vfloat32m1_t dist = __riscv_vfsqrt_v_f32m1(d2, vl);
        vfloat32m1_t val = __riscv_vfadd_vf_f32m1(dist, sum, vl);

        vfloat32m1_t contrib = __riscv_vmerge_vvm_f32m1(__riscv_vfmv_v_f_f32m1(0.0f, vl), val, unvis, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, contrib, vl);

        idx += (int)vl;
    }

    vfloat32m1_t red = __riscv_vfredosum_vs_f32m1_f32m1(vacc, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax);
    ans += __riscv_vfmv_f_s_f32m1_f32(red);
    return ans;
}
