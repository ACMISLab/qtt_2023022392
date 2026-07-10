/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3098
 * Dataset record id: teacher::codenet_74e619b04071e98b_variant_a::grounded_direct_v1
 * sample_id: codenet_74e619b04071e98b_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int reduce_triangle_membership(const float *x, const float *y, int stride, int batch, float *per_item_score, float *total_score)
{
    if (x == 0 || y == 0 || per_item_score == 0 || stride < 4 || batch <= 0) {
        if (total_score != 0) {
            *total_score = 0.0f;
        }
        return 0;
    }

    int inside_count = 0;
    float sum_score = 0.0f;

    for (int b = 0; b < batch; ++b) {
        const float *xb = x + b * stride;
        const float *yb = y + b * stride;
        int left = 0;
        int right = 0;
        float local_score = 0.0f;

        for (int i = 0; i < 3; ++i) {
            int j = i + 1;
            if (j == 3) {
                j = 0;
            }

            float ax = xb[j] - xb[i];
            float ay = yb[j] - yb[i];
            float px = xb[3] - xb[i];
            float py = yb[3] - yb[i];
            float cross = ax * py - px * ay;

            if (cross < 0.0f) {
                right = 1;
                local_score -= cross;
            } else {
                left = 1;
                local_score += cross;
            }
        }

        if ((left ^ right) != 0) {
            per_item_score[b] = local_score;
            sum_score += local_score;
            inside_count += 1;
        } else {
            per_item_score[b] = 0.0f;
        }
    }

    if (total_score != 0) {
        *total_score = sum_score;
    }

    return inside_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_triangle_membership(const float *x, const float *y, int stride, int batch, float *per_item_score, float *total_score)
{
    if (x == 0 || y == 0 || per_item_score == 0 || stride < 4 || batch <= 0) {
        if (total_score != 0) {
            *total_score = 0.0f;
        }
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)batch);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int b = 0; b < batch; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(batch - b));

        const float *xb = x + (ptrdiff_t)b * (ptrdiff_t)stride;
        const float *yb = y + (ptrdiff_t)b * (ptrdiff_t)stride;

        const vfloat32m1_t x0 = __riscv_vlse32_v_f32m1(xb + 0, byte_stride, vl);
        const vfloat32m1_t x1 = __riscv_vlse32_v_f32m1(xb + 1, byte_stride, vl);
        const vfloat32m1_t x2 = __riscv_vlse32_v_f32m1(xb + 2, byte_stride, vl);
        const vfloat32m1_t x3 = __riscv_vlse32_v_f32m1(xb + 3, byte_stride, vl);

        const vfloat32m1_t y0 = __riscv_vlse32_v_f32m1(yb + 0, byte_stride, vl);
        const vfloat32m1_t y1 = __riscv_vlse32_v_f32m1(yb + 1, byte_stride, vl);
        const vfloat32m1_t y2 = __riscv_vlse32_v_f32m1(yb + 2, byte_stride, vl);
        const vfloat32m1_t y3 = __riscv_vlse32_v_f32m1(yb + 3, byte_stride, vl);

        const vfloat32m1_t ax0 = __riscv_vfsub_vv_f32m1(x1, x0, vl);
        const vfloat32m1_t ay0 = __riscv_vfsub_vv_f32m1(y1, y0, vl);
        const vfloat32m1_t px0 = __riscv_vfsub_vv_f32m1(x3, x0, vl);
        const vfloat32m1_t py0 = __riscv_vfsub_vv_f32m1(y3, y0, vl);

        const vfloat32m1_t ax1 = __riscv_vfsub_vv_f32m1(x2, x1, vl);
        const vfloat32m1_t ay1 = __riscv_vfsub_vv_f32m1(y2, y1, vl);
        const vfloat32m1_t px1 = __riscv_vfsub_vv_f32m1(x3, x1, vl);
        const vfloat32m1_t py1 = __riscv_vfsub_vv_f32m1(y3, y1, vl);

        const vfloat32m1_t ax2 = __riscv_vfsub_vv_f32m1(x0, x2, vl);
        const vfloat32m1_t ay2 = __riscv_vfsub_vv_f32m1(y0, y2, vl);
        const vfloat32m1_t px2 = __riscv_vfsub_vv_f32m1(x3, x2, vl);
        const vfloat32m1_t py2 = __riscv_vfsub_vv_f32m1(y3, y2, vl);

        const vfloat32m1_t cross0 =
            __riscv_vfsub_vv_f32m1(__riscv_vfmul_vv_f32m1(ax0, py0, vl), __riscv_vfmul_vv_f32m1(px0, ay0, vl), vl);
        const vfloat32m1_t cross1 =
            __riscv_vfsub_vv_f32m1(__riscv_vfmul_vv_f32m1(ax1, py1, vl), __riscv_vfmul_vv_f32m1(px1, ay1, vl), vl);
        const vfloat32m1_t cross2 =
            __riscv_vfsub_vv_f32m1(__riscv_vfmul_vv_f32m1(ax2, py2, vl), __riscv_vfmul_vv_f32m1(px2, ay2, vl), vl);

        const vfloat32m1_t score = __riscv_vfadd_vv_f32m1(
            __riscv_vfadd_vv_f32m1(__riscv_vfabs_v_f32m1(cross0, vl), __riscv_vfabs_v_f32m1(cross1, vl), vl),
            __riscv_vfabs_v_f32m1(cross2, vl), vl);

        const vbool32_t lt0_0 = __riscv_vmflt_vf_f32m1_b32(cross0, 0.0f, vl);
        const vbool32_t lt0_1 = __riscv_vmflt_vf_f32m1_b32(cross1, 0.0f, vl);
        const vbool32_t lt0_2 = __riscv_vmflt_vf_f32m1_b32(cross2, 0.0f, vl);

        const vbool32_t all_lt0 = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(lt0_0, lt0_1, vl), lt0_2, vl);
        const vbool32_t all_not_lt0 = __riscv_vmand_mm_b32(
            __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(lt0_0, vl), __riscv_vmnot_m_b32(lt0_1, vl), vl),
            __riscv_vmnot_m_b32(lt0_2, vl), vl);
        const vbool32_t inside = __riscv_vmor_mm_b32(all_lt0, all_not_lt0, vl);

        const vfloat32m1_t out =
            __riscv_vmerge_vvm_f32m1(__riscv_vfmv_v_f_f32m1(0.0f, vl), score, inside, vl);
        __riscv_vse32_v_f32m1(per_item_score + b, out, vl);

        vsum = __riscv_vfadd_vv_f32m1(vsum, out, vl);

        const vint32m1_t inc =
            __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), __riscv_vmv_v_x_i32m1(1, vl), inside, vl);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, inc, vl);

        b += (int)vl;
    }

    const vfloat32m1_t sum_red =
        __riscv_vfredosum_vs_f32m1_f32m1(vsum, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
    const float sum_score = __riscv_vfmv_f_s_f32m1_f32(sum_red);
    const vint32m1_t cnt_red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    const int inside_count = __riscv_vmv_x_s_i32m1_i32(cnt_red);

    if (total_score != 0) {
        *total_score = sum_score;
    }

    return inside_count;
}
