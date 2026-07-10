/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6587
 * Dataset record id: teacher::codenet_19c5c370ed3727b0_variant_b::typed_lane_retry_v1
 * sample_id: codenet_19c5c370ed3727b0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_int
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
void analyze_matrix_row_prefix(const int *matrix, int rows, int cols, int *row_feature, int *prefix)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *cur = matrix + r * cols;
        const int *up = (r > 0) ? cur - cols : cur;
        const int *down = (r + 1 < rows) ? cur + cols : cur;
        long long acc = 0;
        int c = 0;

        for (; c + 1 < cols; c += 2) {
            int center0 = cur[c];
            int lap0 = up[c] + down[c] + (c > 0 ? cur[c - 1] : center0) + cur[c + 1] - 4 * center0;
            acc += (long long)lap0 * (c + 1);

            int center1 = cur[c + 1];
            int lap1 = up[c + 1] + down[c + 1] + cur[c] + (c + 2 < cols ? cur[c + 2] : center1) - 4 * center1;
            acc += (long long)lap1 * (c + 2);
        }

        if (c < cols) {
            int center = cur[c];
            int left = (c > 0) ? cur[c - 1] : center;
            int right = center;
            int lap = up[c] + down[c] + left + right - 4 * center;
            acc += (long long)lap * (c + 1);
        }

        row_feature[r] = (int)((acc ^ (acc >> 33)) & 0x7fffffff);
    }

    prefix[0] = 0;
    for (int i = 1; i < rows; ++i) {
        int j = prefix[i - 1];
        while (j > 0 && row_feature[i] != row_feature[j]) {
            j = prefix[j - 1];
        }
        if (row_feature[i] == row_feature[j]) {
            ++j;
        }
        prefix[i] = j;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void analyze_matrix_row_prefix(const int *matrix, int rows, int cols, int *row_feature, int *prefix)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const size_t vlmax32 = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid32 = __riscv_vid_v_u32m1(vlmax32);
    const vint32m1_t vid32_i = __riscv_vreinterpret_v_u32m1_i32m1(vid32);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax32);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax32);

    for (int r = 0; r < rows; ++r) {
        const int *cur = matrix + r * cols;
        const int *up = (r > 0) ? (cur - cols) : cur;
        const int *down = (r + 1 < rows) ? (cur + cols) : cur;
        long long acc = 0;

        {
            int center = cur[0];
            int right = (cols > 1) ? cur[1] : center;
            int lap = up[0] + down[0] + center + right - 4 * center;
            acc += (long long)lap;
        }

        int n_internal = cols - 2;
        if (n_internal > 0) {
            if (n_internal <= (int)vlmax32) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)n_internal);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid);

                const int *p_up = up + 1;
                const int *p_down = down + 1;
                const int *p_left = cur + 0;
                const int *p_center = cur + 1;
                const int *p_right = cur + 2;

                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)p_up, vl);
                vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)p_down, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)p_left, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)p_right, vl);
                vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)p_center, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vup, vdown, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                vint32m1_t vcenter4 = __riscv_vmul_vx_i32m1(vcenter, 4, vl);
                vint32m1_t vlap = __riscv_vsub_vv_i32m1(vsum, vcenter4, vl);

                vint32m1_t vw = __riscv_vadd_vx_i32m1(vid_i, 2, vl);
                vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vlap, vw, vl);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vprod, __riscv_vmv_v_x_i64m1(0, 1), vl);
                acc += (long long)__riscv_vmv_x_s_i64m1_i64(vred);
            } else {
                int n_full = (n_internal / (int)vlmax32) * (int)vlmax32;
                vint64m2_t vacc = vzero64;

                const int *p_up = up + 1;
                const int *p_down = down + 1;
                const int *p_left = cur + 0;
                const int *p_center = cur + 1;
                const int *p_right = cur + 2;

                for (int off = 0; off < n_full; off += (int)vlmax32) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(p_up + off), vlmax32);
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(p_down + off), vlmax32);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(p_left + off), vlmax32);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(p_right + off), vlmax32);
                    vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(p_center + off), vlmax32);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vup, vdown, vlmax32);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vlmax32);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vlmax32);
                    vint32m1_t vcenter4 = __riscv_vmul_vx_i32m1(vcenter, 4, vlmax32);
                    vint32m1_t vlap = __riscv_vsub_vv_i32m1(vsum, vcenter4, vlmax32);

                    vint32m1_t vw = __riscv_vadd_vx_i32m1(vid32_i, off + 2, vlmax32);
                    vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vlap, vw, vlmax32);
                    vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vlmax32);
                }

                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax32);
                acc += (long long)__riscv_vmv_x_s_i64m1_i64(vred);

                for (int cc = 1 + n_full; cc < cols - 1; ++cc) {
                    int center = cur[cc];
                    int lap = up[cc] + down[cc] + cur[cc - 1] + cur[cc + 1] - 4 * center;
                    acc += (long long)lap * (long long)(cc + 1);
                }
            }
        }

        if (cols > 1) {
            int last = cols - 1;
            int center = cur[last];
            int left = cur[last - 1];
            int lap = up[last] + down[last] + left + center - 4 * center;
            acc += (long long)lap * (long long)(last + 1);
        }

        row_feature[r] = (int)((acc ^ (acc >> 33)) & 0x7fffffff);
    }

    prefix[0] = 0;
    for (int i = 1; i < rows; ++i) {
        int j = prefix[i - 1];
        while (j > 0 && row_feature[i] != row_feature[j]) {
            j = prefix[j - 1];
        }
        if (row_feature[i] == row_feature[j]) {
            ++j;
        }
        prefix[i] = j;
    }
}
