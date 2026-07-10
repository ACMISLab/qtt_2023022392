/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7222
 * Dataset record id: teacher::codenet_185e0e3fdd665e83_variant_b::typed_lane_retry_v1
 * sample_id: codenet_185e0e3fdd665e83_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void mirror_neighborhood_accumulate(const float *src, float *dst, int rows, int cols)
{
    int r, c;
    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int up_base = (r > 0 ? (r - 1) : r) * cols;
        int down_base = (r + 1 < rows ? (r + 1) : r) * cols;

        for (c = 0; c < cols; ++c) {
            int mc = cols - 1 - c;
            int left = (mc > 0) ? (mc - 1) : mc;
            int right = (mc + 1 < cols) ? (mc + 1) : mc;

            float center = src[row_base + mc];
            float horizontal = src[row_base + left] + src[row_base + right];
            float vertical = src[up_base + mc] + src[down_base + mc];

            dst[row_base + c] = center * 0.5f + (horizontal + vertical) * 0.125f;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mirror_neighborhood_accumulate(const float *src, float *dst, int rows, int cols)
{
    int r;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int up_base = (r > 0 ? (r - 1) : r) * cols;
        int down_base = (r + 1 < rows ? (r + 1) : r) * cols;

        if (cols == 1) {
            float center = src[row_base];
            float horizontal = src[row_base] + src[row_base];
            float vertical = src[up_base] + src[down_base];
            dst[row_base] = center * 0.5f + (horizontal + vertical) * 0.125f;
            continue;
        }

        {
            int mc = cols - 1;
            int left = mc - 1;
            int right = mc;
            float center = src[row_base + mc];
            float horizontal = src[row_base + left] + src[row_base + right];
            float vertical = src[up_base + mc] + src[down_base + mc];
            dst[row_base] = center * 0.5f + (horizontal + vertical) * 0.125f;
        }

        {
            int mc = 0;
            int left = mc;
            int right = mc + 1;
            float center = src[row_base + mc];
            float horizontal = src[row_base + left] + src[row_base + right];
            float vertical = src[up_base + mc] + src[down_base + mc];
            dst[row_base + cols - 1] = center * 0.5f + (horizontal + vertical) * 0.125f;
        }

        {
            int mc = 1;
            while (mc < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - mc));

                vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(src + row_base + mc, vl);
                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(src + row_base + mc - 1, vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(src + row_base + mc + 1, vl);
                vfloat32m1_t vup = __riscv_vle32_v_f32m1(src + up_base + mc, vl);
                vfloat32m1_t vdown = __riscv_vle32_v_f32m1(src + down_base + mc, vl);

                vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vleft, vright, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vup, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vdown, vl);

                vfloat32m1_t vdst = __riscv_vfmul_vf_f32m1(vcenter, 0.5f, vl);
                vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vsum, 0.125f, vl);
                vdst = __riscv_vfadd_vv_f32m1(vdst, vscaled, vl);

                ptrdiff_t stride = -(ptrdiff_t)sizeof(float);
                float *out = dst + row_base + (cols - 1 - mc);
                __riscv_vsse32_v_f32m1(out, stride, vdst, vl);

                mc += (int)vl;
            }
        }
    }
}
