/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0070
 * Dataset record id: seed_081_codenet_snippet_252604aef7f98cea
 * sample_id: seed_081_codenet_snippet_252604aef7f98cea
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
void seed_fn_081_codenet_snip(const _Float16 *restrict in, int n, float *restrict ratios, int *restrict indices) {
    for (int i = 0; i < n; i++) {
        float x = (float)in[i];
        long long v = (long long)x;
        long long t = v;
        if (t < 0) t = -t;
        int sum = 0;
        if (t == 0) {
            sum = 0;
        } else {
            while (t > 0) {
                sum += (int)(t % 10);
                t /= 10;
            }
        }
        ratios[i] = (sum > 0) ? ((float)v / (float)sum) : 0.0f;
        indices[i] = i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_081_codenet_snip(const _Float16 *restrict in, int n, float *restrict ratios,
                             int *restrict indices)
{
    if (n <= 0) {
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));

        vfloat16m2_t hin = __riscv_vle16_v_f16m2(in + i, vl);
        vfloat32m4_t x = __riscv_vfwcvt_f_f_v_f32m4(hin, vl);
        vint32m4_t v = __riscv_vfcvt_rtz_x_f_v_i32m4(x, vl);

        vbool8_t neg = __riscv_vmslt_vx_i32m4_b8(v, 0, vl);
        vint32m4_t vneg = __riscv_vneg_v_i32m4(v, vl);
        vint32m4_t abs_v = __riscv_vmerge_vvm_i32m4(v, vneg, neg, vl);
        vuint32m4_t t = __riscv_vreinterpret_v_i32m4_u32m4(abs_v);

        vuint32m4_t sum = __riscv_vmv_v_x_u32m4(0, vl);
        for (int k = 0; k < 5; k++) {
            vuint32m4_t digit = __riscv_vremu_vx_u32m4(t, 10, vl);
            sum = __riscv_vadd_vv_u32m4(sum, digit, vl);
            t = __riscv_vdivu_vx_u32m4(t, 10, vl);
        }

        vfloat32m4_t vf = __riscv_vfcvt_f_x_v_f32m4(v, vl);
        vfloat32m4_t sumf = __riscv_vfcvt_f_xu_v_f32m4(sum, vl);
        vbool8_t nz = __riscv_vmsne_vx_u32m4_b8(sum, 0, vl);

        vfloat32m4_t ratio = __riscv_vfdiv_vv_f32m4(vf, sumf, vl);
        vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t out = __riscv_vmerge_vvm_f32m4(zero, ratio, nz, vl);
        __riscv_vse32_v_f32m4(ratios + i, out, vl);

        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vid = __riscv_vadd_vx_u32m4(vid, (unsigned)i, vl);
        __riscv_vse32_v_u32m4((unsigned *)(indices + i), vid, vl);

        i += (int)vl;
    }
}
