/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0217
 * Dataset record id: seed_235_codenet_snippet_2981235d432f1c0c
 * sample_id: seed_235_codenet_snippet_2981235d432f1c0c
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
float seed_fn_235_codenet_snip(const _Float16 *restrict coord, const int *restrict visited, int depth, int visited_size) {
    float sum = 0.0f;
    int active = depth < visited_size ? depth : visited_size;
    for (int i = 1; i < active; ++i) {
        int p1 = visited[i - 1];
        int p2 = visited[i];
        float x1 = (float)coord[p1 * 2];
        float y1 = (float)coord[p1 * 2 + 1];
        float x2 = (float)coord[p2 * 2];
        float y2 = (float)coord[p2 * 2 + 1];
        float dx = x1 - x2;
        float dy = y1 - y2;
        sum += __builtin_sqrtf(dx * dx + dy * dy);
    }

    if (active > 0 && active < visited_size) {
        int first = visited[0];
        int last = visited[active - 1];
        float fx = (float)coord[first * 2];
        float fy = (float)coord[first * 2 + 1];
        float lx = (float)coord[last * 2];
        float ly = (float)coord[last * 2 + 1];
        float dx = lx - fx;
        float dy = ly - fy;
        sum += 0.5f * __builtin_sqrtf(dx * dx + dy * dy);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_235_codenet_snip(const _Float16 *restrict coord, const int *restrict visited,
                              int depth, int visited_size) {
    float sum = 0.0f;
    const int active = depth < visited_size ? depth : visited_size;

    if (active > 1) {
        const size_t seg_count = (size_t)(active - 1);
        const size_t vlmax = __riscv_vsetvl_e32m1(seg_count);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        size_t s = 0;
        while (s < seg_count) {
            const size_t vl = __riscv_vsetvl_e32m1(seg_count - s);

            const unsigned int *p1p = (const unsigned int *)(visited + s);
            const unsigned int *p2p = (const unsigned int *)(visited + s + 1);
            vuint32m1_t p1 = __riscv_vle32_v_u32m1(p1p, vl);
            vuint32m1_t p2 = __riscv_vle32_v_u32m1(p2p, vl);

            vuint32m1_t base1 = __riscv_vsll_vx_u32m1(p1, 2, vl);
            vuint32m1_t base2 = __riscv_vsll_vx_u32m1(p2, 2, vl);
            vuint32m1_t offx1 = base1;
            vuint32m1_t offy1 = __riscv_vadd_vx_u32m1(base1, 2, vl);
            vuint32m1_t offx2 = base2;
            vuint32m1_t offy2 = __riscv_vadd_vx_u32m1(base2, 2, vl);

            vfloat16mf2_t x1h = __riscv_vluxei32_v_f16mf2(coord, offx1, vl);
            vfloat16mf2_t y1h = __riscv_vluxei32_v_f16mf2(coord, offy1, vl);
            vfloat16mf2_t x2h = __riscv_vluxei32_v_f16mf2(coord, offx2, vl);
            vfloat16mf2_t y2h = __riscv_vluxei32_v_f16mf2(coord, offy2, vl);

            vfloat32m1_t x1 = __riscv_vfwcvt_f_f_v_f32m1(x1h, vl);
            vfloat32m1_t y1 = __riscv_vfwcvt_f_f_v_f32m1(y1h, vl);
            vfloat32m1_t x2 = __riscv_vfwcvt_f_f_v_f32m1(x2h, vl);
            vfloat32m1_t y2 = __riscv_vfwcvt_f_f_v_f32m1(y2h, vl);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(x1, x2, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(y1, y2, vl);
            vfloat32m1_t sq = __riscv_vfmul_vv_f32m1(dx, dx, vl);
            sq = __riscv_vfmacc_vv_f32m1(sq, dy, dy, vl);
            vfloat32m1_t dist = __riscv_vfsqrt_v_f32m1(sq, vl);

            vacc = __riscv_vfadd_vv_f32m1(vacc, dist, vl);
            s += vl;
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);
    }

    if (active > 0 && active < visited_size) {
        const int first = visited[0];
        const int last = visited[active - 1];
        const float fx = (float)coord[first * 2];
        const float fy = (float)coord[first * 2 + 1];
        const float lx = (float)coord[last * 2];
        const float ly = (float)coord[last * 2 + 1];
        const float dx = lx - fx;
        const float dy = ly - fy;
        sum += 0.5f * __builtin_sqrtf(dx * dx + dy * dy);
    }
    return sum;
}
