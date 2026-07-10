/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5732
 * Dataset record id: teacher::codenet_eb4f7664e394aa3c_variant_b::grounded_direct_v1
 * sample_id: codenet_eb4f7664e394aa3c_variant_b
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
long long matrix_wave_accumulate(const int *input, long long *output, int rows, int cols)
{
    int r, c;

    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        long long a = 0;
        long long b = 0;

        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            long long above = (r > 0) ? output[idx - cols] : 0;
            long long curr = (long long)input[idx] + above + a + b;

            output[idx] = curr;
            a = b;
            b = curr;
        }
    }

    return output[(rows - 1) * cols + (cols - 1)];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long matrix_wave_accumulate(const int *input, long long *output, int rows, int cols)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *in_row = input + (ptrdiff_t)r * (ptrdiff_t)cols;
        long long *out_row = output + (ptrdiff_t)r * (ptrdiff_t)cols;
        const long long *above_row = (r > 0) ? (output + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols) : (const long long *)0;

        long long a = 0;
        long long b = 0;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));

            vint64m1_t vabove = (r > 0) ? __riscv_vle64_v_i64m1((const int64_t *)(above_row + c), vl)
                                        : __riscv_vmv_v_x_i64m1(0, vl);

            vint32mf2_t vin32 = __riscv_vle32_v_i32mf2((const int32_t *)(in_row + c), vl);
            vint64m1_t vin64 = __riscv_vsext_vf2_i64m1(vin32, vl);
            vint64m1_t vbase = __riscv_vadd_vv_i64m1(vin64, vabove, vl);

            vint64m1_t m00 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t m01 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t m10 = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t m11 = __riscv_vmv_v_x_i64m1(0, vl);

            vint64m1_t v0 = vbase;
            vint64m1_t v1 = __riscv_vmv_v_x_i64m1(0, vl);

            vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

            for (size_t offset = 1; offset < vl; offset <<= 1) {
                vbool64_t m = __riscv_vmsgeu_vx_u64m1_b64(vid, offset, vl);

                vint64m1_t sm00 = __riscv_vslideup_vx_i64m1(m00, m00, offset, vl);
                vint64m1_t sm01 = __riscv_vslideup_vx_i64m1(m01, m01, offset, vl);
                vint64m1_t sm10 = __riscv_vslideup_vx_i64m1(m10, m10, offset, vl);
                vint64m1_t sm11 = __riscv_vslideup_vx_i64m1(m11, m11, offset, vl);

                vint64m1_t sv0 = __riscv_vslideup_vx_i64m1(v0, v0, offset, vl);
                vint64m1_t sv1 = __riscv_vslideup_vx_i64m1(v1, v1, offset, vl);

                vint64m1_t nm00 = __riscv_vadd_vv_i64m1(__riscv_vmul_vv_i64m1(m00, sm00, vl),
                                                       __riscv_vmul_vv_i64m1(m01, sm10, vl), vl);
                vint64m1_t nm01 = __riscv_vadd_vv_i64m1(__riscv_vmul_vv_i64m1(m00, sm01, vl),
                                                       __riscv_vmul_vv_i64m1(m01, sm11, vl), vl);
                vint64m1_t nm10 = __riscv_vadd_vv_i64m1(__riscv_vmul_vv_i64m1(m10, sm00, vl),
                                                       __riscv_vmul_vv_i64m1(m11, sm10, vl), vl);
                vint64m1_t nm11 = __riscv_vadd_vv_i64m1(__riscv_vmul_vv_i64m1(m10, sm01, vl),
                                                       __riscv_vmul_vv_i64m1(m11, sm11, vl), vl);

                vint64m1_t tv0 = __riscv_vadd_vv_i64m1(__riscv_vmul_vv_i64m1(m00, sv0, vl),
                                                      __riscv_vmul_vv_i64m1(m01, sv1, vl), vl);
                vint64m1_t tv1 = __riscv_vadd_vv_i64m1(__riscv_vmul_vv_i64m1(m10, sv0, vl),
                                                      __riscv_vmul_vv_i64m1(m11, sv1, vl), vl);
                vint64m1_t nv0 = __riscv_vadd_vv_i64m1(tv0, v0, vl);
                vint64m1_t nv1 = __riscv_vadd_vv_i64m1(tv1, v1, vl);

                m00 = __riscv_vmerge_vvm_i64m1(m00, nm00, m, vl);
                m01 = __riscv_vmerge_vvm_i64m1(m01, nm01, m, vl);
                m10 = __riscv_vmerge_vvm_i64m1(m10, nm10, m, vl);
                m11 = __riscv_vmerge_vvm_i64m1(m11, nm11, m, vl);
                v0 = __riscv_vmerge_vvm_i64m1(v0, nv0, m, vl);
                v1 = __riscv_vmerge_vvm_i64m1(v1, nv1, m, vl);
            }

            vint64m1_t vbv = __riscv_vmv_v_x_i64m1((int64_t)b, vl);
            vint64m1_t vav = __riscv_vmv_v_x_i64m1((int64_t)a, vl);

            vint64m1_t st0 = __riscv_vadd_vv_i64m1(
                __riscv_vadd_vv_i64m1(__riscv_vmul_vv_i64m1(m00, vbv, vl), __riscv_vmul_vv_i64m1(m01, vav, vl), vl),
                v0, vl);

            __riscv_vse64_v_i64m1((int64_t *)(out_row + c), st0, vl);

            if (vl == 1) {
                a = b;
                b = out_row[c];
            } else {
                a = out_row[c + (ptrdiff_t)vl - 2];
                b = out_row[c + (ptrdiff_t)vl - 1];
            }

            c += (int)vl;
        }
    }

    return output[(rows - 1) * (ptrdiff_t)cols + (cols - 1)];
}
