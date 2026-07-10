/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0086
 * Dataset record id: seed_097_codenet_snippet_97155c5480ac639a
 * sample_id: seed_097_codenet_snippet_97155c5480ac639a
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
int seed_fn_097_codenet_snip(const _Float16 *restrict a, int N, int x, int y) {
    int limit = N < 100 ? N : 100;
    float b[100];
    int d[100];
    int j = 0;
    float q = -1.0f;

    for (int i = 0; i < limit; ++i) {
        int idx = 3 * i;
        float ax = (float)a[idx];
        float ay = (float)a[idx + 1];
        float ah = (float)a[idx + 2];
        float dx = ax - (float)x;
        float dy = ay - (float)y;
        if (dx < 0.0f) {
            dx = -dx;
        }
        if (dy < 0.0f) {
            dy = -dy;
        }
        b[i] = ah + dx + dy;
        d[i] = -1;
        if (ah > 0.0f && b[i] > q) {
            q = b[i];
        }
    }

    if (q < 0.0f) {
        return 0;
    }

    for (int i = 0; i < limit; ++i) {
        float ah = (float)a[3 * i + 2];
        if (ah <= 0.0f && b[i] >= q) {
            d[j++] = i;
        }
    }
    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_097_codenet_snip(const _Float16 *restrict a, int N, int x, int y) {
    int limit = N < 100 ? N : 100;
    if (limit <= 0) {
        return 0;
    }

    float fx = (float)x;
    float fy = (float)y;
    ptrdiff_t stride = (ptrdiff_t)(3 * sizeof(_Float16));

    size_t vlmax = __riscv_vsetvl_e32m2((size_t)limit);
    vfloat32m2_t vmax = __riscv_vfmv_v_f_f32m2(-1.0f, vlmax);

    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(limit - i));
        const _Float16 *base = a + 3 * i;
        vfloat16m1_t ax16 = __riscv_vlse16_v_f16m1(base, stride, vl);
        vfloat16m1_t ay16 = __riscv_vlse16_v_f16m1(base + 1, stride, vl);
        vfloat16m1_t ah16 = __riscv_vlse16_v_f16m1(base + 2, stride, vl);
        vfloat32m2_t ax32 = __riscv_vfwcvt_f_f_v_f32m2(ax16, vl);
        vfloat32m2_t ay32 = __riscv_vfwcvt_f_f_v_f32m2(ay16, vl);
        vfloat32m2_t ah32 = __riscv_vfwcvt_f_f_v_f32m2(ah16, vl);
        vl = __riscv_vsetvl_e32m2(vl);

        vfloat32m2_t dx32 = __riscv_vfsub_vf_f32m2(ax32, fx, vl);
        vfloat32m2_t dy32 = __riscv_vfsub_vf_f32m2(ay32, fy, vl);
        dx32 = __riscv_vfsgnjx_vv_f32m2(dx32, dx32, vl);
        dy32 = __riscv_vfsgnjx_vv_f32m2(dy32, dy32, vl);
        vfloat32m2_t score32 = __riscv_vfadd_vv_f32m2(ah32, dx32, vl);
        score32 = __riscv_vfadd_vv_f32m2(score32, dy32, vl);

        vbool16_t mpos = __riscv_vmfgt_vf_f32m2_b16(ah32, 0.0f, vl);
        vmax = __riscv_vfmax_vv_f32m2_m(mpos, vmax, score32, vl);
        i += (int)vl;
    }

    vfloat32m1_t red =
        __riscv_vfredmax_vs_f32m2_f32m1(vmax, __riscv_vfmv_v_f_f32m1(-1.0f, 1), vlmax);
    float q = __riscv_vfmv_f_s_f32m1_f32(red);
    if (q < 0.0f) {
        return 0;
    }

    vuint32m2_t vcount = __riscv_vmv_v_x_u32m2(0, vlmax);
    i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(limit - i));
        const _Float16 *base = a + 3 * i;
        vfloat16m1_t ax16 = __riscv_vlse16_v_f16m1(base, stride, vl);
        vfloat16m1_t ay16 = __riscv_vlse16_v_f16m1(base + 1, stride, vl);
        vfloat16m1_t ah16 = __riscv_vlse16_v_f16m1(base + 2, stride, vl);
        vfloat32m2_t ax32 = __riscv_vfwcvt_f_f_v_f32m2(ax16, vl);
        vfloat32m2_t ay32 = __riscv_vfwcvt_f_f_v_f32m2(ay16, vl);
        vfloat32m2_t ah32 = __riscv_vfwcvt_f_f_v_f32m2(ah16, vl);
        vl = __riscv_vsetvl_e32m2(vl);

        vfloat32m2_t dx32 = __riscv_vfsub_vf_f32m2(ax32, fx, vl);
        vfloat32m2_t dy32 = __riscv_vfsub_vf_f32m2(ay32, fy, vl);
        dx32 = __riscv_vfsgnjx_vv_f32m2(dx32, dx32, vl);
        dy32 = __riscv_vfsgnjx_vv_f32m2(dy32, dy32, vl);
        vfloat32m2_t score32 = __riscv_vfadd_vv_f32m2(ah32, dx32, vl);
        score32 = __riscv_vfadd_vv_f32m2(score32, dy32, vl);

        vbool16_t mah = __riscv_vmfle_vf_f32m2_b16(ah32, 0.0f, vl);
        vbool16_t msc = __riscv_vmfge_vf_f32m2_b16(score32, q, vl);
        vbool16_t m = __riscv_vmand_mm_b16(mah, msc, vl);
        vcount = __riscv_vadd_vx_u32m2_m(m, vcount, 1, vl);
        i += (int)vl;
    }

    vuint32m1_t sum =
        __riscv_vredsum_vs_u32m2_u32m1(vcount, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(sum);
}
