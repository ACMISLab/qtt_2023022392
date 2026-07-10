/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0211
 * Dataset record id: seed_229_codenet_snippet_251ba83fd32b5f1b
 * sample_id: seed_229_codenet_snippet_251ba83fd32b5f1b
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
float seed_fn_229_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, const int *restrict arr, int n, int rounds) {
    int cnt = 0;
    float total = 0.0f;
    for (int r = 0; r < rounds; r++) {
        for (int i = 1; i < n; i++) {
            int i0 = arr[(i + r) % n];
            int i1 = arr[(i - 1 + r) % n];
            float dx = (float)px[i0] - (float)px[i1];
            float dy = (float)py[i0] - (float)py[i1];
            total += dx * dx + dy * dy;
        }
        cnt++;
    }
    if (cnt == 0) return 0.0f;
    return total / (float)cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_229_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, const int *restrict arr, int n, int rounds) {
    float total = 0.0f;
    if (rounds <= 0) return 0.0f;
    if (n <= 1) return 0.0f;

    int cnt = rounds;
    size_t n_s = (size_t)n;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vfloat16mf2_t vzero16 = __riscv_vfmv_v_f_f16mf2((_Float16)0.0f, vlmax);
    vfloat32m1_t vzero32 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int r = 0; r < rounds; r++) {
        int off = r % n;

        vfloat32m1_t vacc = vzero32;
        float scalar_edge = 0.0f;

        int start1 = off + 1;
        size_t len1 = (start1 < n) ? (size_t)(n - start1) : 0u;
        const uint32_t *arr0_1 = (const uint32_t *)(arr + start1);
        const uint32_t *arr1_1 = (const uint32_t *)(arr + start1 - 1);

        for (size_t idx = 0; idx < len1; idx += vlmax) {
            size_t remaining = len1 - idx;
            vbool32_t mask_n =
                __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            vuint32m1_t i0 =
                __riscv_vle32_v_u32m1_tumu(mask_n, vzero_u32, arr0_1 + idx, vlmax);
            vuint32m1_t i1 =
                __riscv_vle32_v_u32m1_tumu(mask_n, vzero_u32, arr1_1 + idx, vlmax);

            vuint32m1_t o0 = __riscv_vsll_vx_u32m1(i0, 1, vlmax);
            vuint32m1_t o1 = __riscv_vsll_vx_u32m1(i1, 1, vlmax);

            vfloat16mf2_t px0 =
                __riscv_vloxei32_v_f16mf2_tumu(mask_n, vzero16, px, o0, vlmax);
            vfloat16mf2_t px1 =
                __riscv_vloxei32_v_f16mf2_tumu(mask_n, vzero16, px, o1, vlmax);
            vfloat16mf2_t py0 =
                __riscv_vloxei32_v_f16mf2_tumu(mask_n, vzero16, py, o0, vlmax);
            vfloat16mf2_t py1 =
                __riscv_vloxei32_v_f16mf2_tumu(mask_n, vzero16, py, o1, vlmax);

            vfloat32m1_t fpx0 = __riscv_vfwcvt_f_f_v_f32m1(px0, vlmax);
            vfloat32m1_t fpx1 = __riscv_vfwcvt_f_f_v_f32m1(px1, vlmax);
            vfloat32m1_t fpy0 = __riscv_vfwcvt_f_f_v_f32m1(py0, vlmax);
            vfloat32m1_t fpy1 = __riscv_vfwcvt_f_f_v_f32m1(py1, vlmax);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(fpx0, fpx1, vlmax);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(fpy0, fpy1, vlmax);
            vfloat32m1_t dx2 = __riscv_vfmul_vv_f32m1(dx, dx, vlmax);
            vfloat32m1_t dy2 = __riscv_vfmul_vv_f32m1(dy, dy, vlmax);
            vfloat32m1_t seg = __riscv_vfadd_vv_f32m1(dx2, dy2, vlmax);
            vacc = __riscv_vfadd_vv_f32m1(vacc, seg, vlmax);
        }

        if (off > 0) {
            int i0s = arr[0];
            int i1s = arr[n - 1];
            float dxs = (float)px[i0s] - (float)px[i1s];
            float dys = (float)py[i0s] - (float)py[i1s];
            scalar_edge += dxs * dxs + dys * dys;

            size_t len2 = (size_t)(off - 1);
            const uint32_t *arr0_2 = (const uint32_t *)(arr + 1);
            const uint32_t *arr1_2 = (const uint32_t *)(arr + 0);

            for (size_t idx = 0; idx < len2; idx += vlmax) {
                size_t remaining = len2 - idx;
                vbool32_t mask_n =
                    __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

                vuint32m1_t i0 =
                    __riscv_vle32_v_u32m1_tumu(mask_n, vzero_u32, arr0_2 + idx, vlmax);
                vuint32m1_t i1 =
                    __riscv_vle32_v_u32m1_tumu(mask_n, vzero_u32, arr1_2 + idx, vlmax);

                vuint32m1_t o0 = __riscv_vsll_vx_u32m1(i0, 1, vlmax);
                vuint32m1_t o1 = __riscv_vsll_vx_u32m1(i1, 1, vlmax);

                vfloat16mf2_t px0 =
                    __riscv_vloxei32_v_f16mf2_tumu(mask_n, vzero16, px, o0, vlmax);
                vfloat16mf2_t px1 =
                    __riscv_vloxei32_v_f16mf2_tumu(mask_n, vzero16, px, o1, vlmax);
                vfloat16mf2_t py0 =
                    __riscv_vloxei32_v_f16mf2_tumu(mask_n, vzero16, py, o0, vlmax);
                vfloat16mf2_t py1 =
                    __riscv_vloxei32_v_f16mf2_tumu(mask_n, vzero16, py, o1, vlmax);

                vfloat32m1_t fpx0 = __riscv_vfwcvt_f_f_v_f32m1(px0, vlmax);
                vfloat32m1_t fpx1 = __riscv_vfwcvt_f_f_v_f32m1(px1, vlmax);
                vfloat32m1_t fpy0 = __riscv_vfwcvt_f_f_v_f32m1(py0, vlmax);
                vfloat32m1_t fpy1 = __riscv_vfwcvt_f_f_v_f32m1(py1, vlmax);

                vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(fpx0, fpx1, vlmax);
                vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(fpy0, fpy1, vlmax);
                vfloat32m1_t dx2 = __riscv_vfmul_vv_f32m1(dx, dx, vlmax);
                vfloat32m1_t dy2 = __riscv_vfmul_vv_f32m1(dy, dy, vlmax);
                vfloat32m1_t seg = __riscv_vfadd_vv_f32m1(dx2, dy2, vlmax);
                vacc = __riscv_vfadd_vv_f32m1(vacc, seg, vlmax);
            }
        }

        vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero32, vlmax);
        float round_sum = __riscv_vfmv_f_s_f32m1_f32(vred) + scalar_edge;
        total += round_sum;
    }

    return total / (float)cnt;
}
