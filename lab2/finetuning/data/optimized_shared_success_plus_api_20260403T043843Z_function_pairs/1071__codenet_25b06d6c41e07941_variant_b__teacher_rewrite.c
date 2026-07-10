/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1071
 * Dataset record id: teacher::codenet_25b06d6c41e07941_variant_b::grounded_direct_v1
 * sample_id: codenet_25b06d6c41e07941_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long matrix_shell_energy(const int *a, int rows, int cols, int d) {
    if (a == 0 || d <= 0 || rows <= 2 * d || cols <= 2 * d) {
        return 0;
    }

    long long energy = 0;
    for (int r = d; r <= rows - 1 - d; r += d) {
        for (int c = d; c <= cols - 1 - d; c += d) {
            long long local_sum = 0;
            for (int rr = r - d; rr <= r + d; rr += d) {
                for (int cc = c - d; cc <= c + d; cc += d) {
                    local_sum += a[rr * cols + cc];
                }
            }

            long long w = (long long)(r + c) * (long long)(r + c) * d;
            energy += local_sum * w;
        }
    }

    return energy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long matrix_shell_energy(const int *a, int rows, int cols, int d)
{
    if (a == 0 || d <= 0 || rows <= 2 * d || cols <= 2 * d) {
        return 0;
    }

    const int r_end = rows - 1 - d;
    const int c_end = cols - 1 - d;
    const int c_count = (c_end - d) / d + 1;
    const long byte_stride = (long)d * (long)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int r = d; r <= r_end; r += d) {
        const int *row0 = a + (r - d) * cols;
        const int *row1 = a + r * cols;
        const int *row2 = a + (r + d) * cols;

        int pos = 0;
        while (pos < c_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_count - pos));
            int c = d + pos * d;

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol32 = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, (uint32_t)d, vl), (uint32_t)c, vl);
            vuint64m2_t vcol64 = __riscv_vzext_vf2_u64m2(vcol32, vl);
            vint64m2_t vcol = __riscv_vreinterpret_v_u64m2_i64m2(vcol64);

            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
            vint32m1_t v;

            v = __riscv_vlse32_v_i32m1(row0 + (c - d), byte_stride, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v, vl), vl);
            v = __riscv_vlse32_v_i32m1(row0 + c, byte_stride, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v, vl), vl);
            v = __riscv_vlse32_v_i32m1(row0 + (c + d), byte_stride, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v, vl), vl);

            v = __riscv_vlse32_v_i32m1(row1 + (c - d), byte_stride, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v, vl), vl);
            v = __riscv_vlse32_v_i32m1(row1 + c, byte_stride, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v, vl), vl);
            v = __riscv_vlse32_v_i32m1(row1 + (c + d), byte_stride, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v, vl), vl);

            v = __riscv_vlse32_v_i32m1(row2 + (c - d), byte_stride, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v, vl), vl);
            v = __riscv_vlse32_v_i32m1(row2 + c, byte_stride, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v, vl), vl);
            v = __riscv_vlse32_v_i32m1(row2 + (c + d), byte_stride, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v, vl), vl);

            vint64m2_t vrc = __riscv_vadd_vx_i64m2(vcol, (int64_t)r, vl);
            vint64m2_t vw = __riscv_vmul_vv_i64m2(vrc, vrc, vl);
            vw = __riscv_vmul_vx_i64m2(vw, (int64_t)d, vl);

            vacc = __riscv_vmacc_vv_i64m2(vacc, vsum, vw, vl);

            pos += (int)vl;
        }
    }

    size_t vl = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
