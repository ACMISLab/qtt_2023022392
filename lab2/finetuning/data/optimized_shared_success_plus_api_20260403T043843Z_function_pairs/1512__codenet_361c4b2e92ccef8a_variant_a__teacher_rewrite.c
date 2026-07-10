/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1512
 * Dataset record id: teacher::codenet_361c4b2e92ccef8a_variant_a::grounded_direct_v1
 * sample_id: codenet_361c4b2e92ccef8a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int count_strided_quadruples_equal_target(const int *data, int length, int stride, int target)
{
    int count = 0;
    if (data == 0 || length < 4 || stride <= 0) {
        return 0;
    }

    for (int a = 0; a < length - 3; ++a) {
        int va = data[a * stride];
        for (int b = a + 1; b < length - 2; ++b) {
            int vb = data[b * stride];
            for (int c = b + 1; c < length - 1; ++c) {
                int partial = va + vb + data[c * stride];
                for (int d = c + 1; d < length; ++d) {
                    if (partial + data[d * stride] == target) {
                        count += 1;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruples_equal_target(const int *data, int length, int stride, int target)
{
    if (data == 0 || length < 4 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t idx_stride = (ptrdiff_t)stride;
    const ptrdiff_t byte_stride = idx_stride * (ptrdiff_t)sizeof(int);
    int count = 0;

    for (int a = 0; a < length - 3; ++a) {
        int va = data[(ptrdiff_t)a * idx_stride];
        for (int b = a + 1; b < length - 2; ++b) {
            int vb = data[(ptrdiff_t)b * idx_stride];
            for (int c = b + 1; c < length - 1; ++c) {
                int partial = va + vb + data[(ptrdiff_t)c * idx_stride];

                int d = c + 1;
                int remaining_total = length - d;
                if (remaining_total <= 0) continue;

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining_total);
                int vlmax_i = (int)vlmax;
                if (vlmax_i <= 0) {
                    for (; d < length; ++d) {
                        if (partial + data[(ptrdiff_t)d * idx_stride] == target) count += 1;
                    }
                    continue;
                }

                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
                int full_end = d + (remaining_total / vlmax_i) * vlmax_i;
                for (; d < full_end; d += vlmax_i) {
                    const int32_t *base = (const int32_t *)(data + (ptrdiff_t)d * idx_stride);
                    vint32m1_t vd = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vd, partial, vlmax);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vsum, target, vlmax);
                    vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vlmax);
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
                count += (int)__riscv_vmv_x_s_i32m1_i32(vred);

                for (; d < length; ++d) {
                    if (partial + data[(ptrdiff_t)d * idx_stride] == target) count += 1;
                }
            }
        }
    }

    return count;
}
