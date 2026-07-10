/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0018
 * Dataset record id: seed_020_codenet_snippet_0ed10df88397130c
 * sample_id: seed_020_codenet_snippet_0ed10df88397130c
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
void seed_fn_020_codenet_snip(const _Float16 *restrict v, int a, float *restrict avg_out, int *restrict cnt_out)
{
    if (a <= 0) {
        avg_out[0] = 0.0f;
        cnt_out[0] = 0;
        return;
    }
    int cnt = 1;
    float avg = (float)v[0];
    for (int i = 1; i < a; ++i) {
        float cur = (float)v[i];
        float prev = (float)v[i - 1];
        avg += cur;
        if (cur != prev) {
            cnt = 0;
        }
        cnt++;
    }
    avg_out[0] = avg;
    cnt_out[0] = cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_020_codenet_snip(const _Float16 *restrict v, int a, float *restrict avg_out, int *restrict cnt_out)
{
    if (a <= 0) {
        avg_out[0] = 0.0f;
        cnt_out[0] = 0;
        return;
    }
    float carry = (float)v[0];
    int idx = 1;
    while (idx < a) {
        int block = a - idx;
        if (block > 16) {
            block = 16;
        }
        size_t vl = __riscv_vsetvl_e16mf2((size_t)block);

        vfloat16mf2_t hv = __riscv_vle16_v_f16mf2(v + idx, vl);
        vfloat32m1_t vx = __riscv_vfwcvt_f_f_v_f32m1(hv, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(carry, vl);

        for (size_t j = 0; j < vl; ++j) {
            vuint32m1_t vj = __riscv_vmv_v_x_u32m1((uint32_t)j, vl);
            vfloat32m1_t xj = __riscv_vrgather_vv_f32m1(vx, vj, vl);
            vbool32_t mge = __riscv_vmsgeu_vx_u32m1_b32(vid, (uint32_t)j, vl);

            vfloat32m1_t tmp = __riscv_vfadd_vv_f32m1(acc, xj, vl);
            acc = __riscv_vmerge_vvm_f32m1(acc, tmp, mge, vl);
        }

        vfloat32m1_t tail = __riscv_vslidedown_vx_f32m1(acc, vl - 1, vl);
        carry = __riscv_vfmv_f_s_f32m1_f32(tail);

        idx += (int)vl;
    }

    int cnt = 1;
    for (int i = 1; i < a; ++i) {
        float cur = (float)v[i];
        float prev = (float)v[i - 1];
        if (cur != prev) {
            cnt = 0;
        }
        cnt++;
    }

    float avg = carry;
    avg_out[0] = avg;
    cnt_out[0] = cnt;
}
