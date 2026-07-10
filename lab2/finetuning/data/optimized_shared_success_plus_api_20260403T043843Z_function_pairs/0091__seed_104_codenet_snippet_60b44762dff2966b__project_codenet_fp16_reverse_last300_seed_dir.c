/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0091
 * Dataset record id: seed_104_codenet_snippet_60b44762dff2966b
 * sample_id: seed_104_codenet_snippet_60b44762dff2966b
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
double seed_fn_104_codenet_snip(const _Float16 *restrict in, const int *restrict cnt, float *restrict memo, int N, int max1, int max2, int max3) {
    int span = N > 0 ? N : 1;
    float p = (float)cnt[0];
    float den = (float)N - p;
    if (den <= 0.0f) {
        return 0.0;
    }
    float d = (float)N / den;
    int j = 0;
    for (int i = 1; i <= 3; ++i) {
        if (cnt[i] == 0) {
            continue;
        }
        int c1 = cnt[1];
        int c2 = cnt[2];
        int c3 = cnt[3];
        if (i == 1) {
            c1 -= 1;
        } else if (i == 2) {
            c2 -= 1;
            c1 += 1;
        } else {
            c3 -= 1;
            c2 += 1;
        }
        ++j;
        float sub = 0.0f;
        if (c1 >= 0 && c2 >= 0 && c3 >= 0 && c1 <= max1 && c2 <= max2 && c3 <= max3) {
            int idx2 = ((c1 * (max2 + 1)) + c2) * (max3 + 1) + c3;
            sub = memo[idx2];
        }
        float x = (float)in[(i + j) % span];
        d += (sub + 0.25f * x) * (float)cnt[i] / den;
    }
    if (cnt[1] >= 0 && cnt[2] >= 0 && cnt[3] >= 0 && cnt[1] <= max1 && cnt[2] <= max2 && cnt[3] <= max3) {
        int idx = ((cnt[1] * (max2 + 1)) + cnt[2]) * (max3 + 1) + cnt[3];
        memo[idx] = d;
    }
    return (double)d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_104_codenet_snip(const _Float16 *restrict in, const int *restrict cnt, float *restrict memo, int N,
                               int max1, int max2, int max3) {
    const uint32_t span = (uint32_t)((N > 0) ? N : 1);
    const float p = (float)cnt[0];
    const float den = (float)N - p;
    if (den <= 0.0f) {
        return 0.0;
    }

    float sub_arr[3] = {0.0f, 0.0f, 0.0f};
    int cnt1 = cnt[1];
    int cnt2 = cnt[2];
    int cnt3 = cnt[3];
    int j = 0;
    for (int i = 1; i <= 3; ++i) {
        if (cnt[i] == 0) {
            continue;
        }
        int c1 = cnt1;
        int c2 = cnt2;
        int c3 = cnt3;
        if (i == 1) {
            c1 -= 1;
        } else if (i == 2) {
            c2 -= 1;
            c1 += 1;
        } else {
            c3 -= 1;
            c2 += 1;
        }
        ++j;
        float sub = 0.0f;
        if (c1 >= 0 && c2 >= 0 && c3 >= 0 && c1 <= max1 && c2 <= max2 && c3 <= max3) {
            const int idx2 = ((c1 * (max2 + 1)) + c2) * (max3 + 1) + c3;
            sub = memo[idx2];
        }
        sub_arr[i - 1] = sub;
    }

    const uint32_t nz1 = (cnt1 != 0);
    const uint32_t nz2 = (cnt2 != 0);
    const uint32_t nz3 = (cnt3 != 0);
    const uint32_t j_arr[3] = {nz1, nz1 + nz2, nz1 + nz2 + nz3};

    const size_t vl = __riscv_vsetvl_e32m1(3);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, 1, vl); // [1,2,3]
    const vuint32m1_t vj = __riscv_vle32_v_u32m1(j_arr, vl);

    const vuint32m1_t vidx = __riscv_vremu_vx_u32m1(__riscv_vadd_vv_u32m1(vi, vj, vl), span, vl);
    const vuint32m1_t vbytes = __riscv_vsll_vx_u32m1(vidx, 1, vl);
    const vfloat16mf2_t x_h = __riscv_vluxei32_v_f16mf2(in, vbytes, vl);
    const vfloat32m1_t x = __riscv_vfwcvt_f_f_v_f32m1(x_h, vl);

    const vfloat32m1_t sub_v = __riscv_vle32_v_f32m1(sub_arr, vl);
    const vint32m1_t cnt_v_i32 = __riscv_vle32_v_i32m1(cnt + 1, vl);
    const vfloat32m1_t cnt_v = __riscv_vfcvt_f_x_v_f32m1(cnt_v_i32, vl);

    const float inv_den = 1.0f / den;
    const vfloat32m1_t term = __riscv_vfadd_vv_f32m1(sub_v, __riscv_vfmul_vf_f32m1(x, 0.25f, vl), vl);
    const vfloat32m1_t contrib = __riscv_vfmul_vf_f32m1(__riscv_vfmul_vv_f32m1(term, cnt_v, vl), inv_den, vl);

    const vfloat32m1_t sumv = __riscv_vfredosum_vs_f32m1_f32m1(contrib, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
    float d = (float)N * inv_den + __riscv_vfmv_f_s_f32m1_f32(sumv);

    if (cnt1 >= 0 && cnt2 >= 0 && cnt3 >= 0 && cnt1 <= max1 && cnt2 <= max2 && cnt3 <= max3) {
        const int idx = ((cnt1 * (max2 + 1)) + cnt2) * (max3 + 1) + cnt3;
        memo[idx] = d;
    }
    return (double)d;
}
