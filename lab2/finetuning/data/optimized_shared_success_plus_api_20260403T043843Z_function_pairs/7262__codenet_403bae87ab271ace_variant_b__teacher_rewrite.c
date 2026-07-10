/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7262
 * Dataset record id: teacher::codenet_403bae87ab271ace_variant_b::grounded_direct_v1
 * sample_id: codenet_403bae87ab271ace_variant_b
 * split: test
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
int neighborhood_min_digit_3x3(const int *matrix, int rows, int cols, int stride, int *out, int out_stride) {
    if (matrix == 0 || out == 0) return -1;
    if (rows < 3 || cols < 3) return -1;
    if (stride < cols || out_stride < (cols - 2)) return -1;

    int r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int acc = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    int raw = matrix[rr * stride + cc];
                    unsigned int v = raw < 0 ? (unsigned int)(-(long long)raw) : (unsigned int)raw;
                    int min_digit = 9;

                    if (v == 0U) {
                        min_digit = 0;
                    } else {
                        while (v >= 10U) {
                            int d = (int)(v % 10U);
                            if (d < min_digit) min_digit = d;
                            v /= 10U;
                        }
                        if ((int)v < min_digit) min_digit = (int)v;
                    }

                    acc += min_digit;
                    cc++;
                }
                rr++;
            }

            out[(r - 1) * out_stride + (c - 1)] = acc;
            c++;
        }
        r++;
    }

    return (rows - 2) * (cols - 2);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_min_digit_3x3(const int *matrix, int rows, int cols, int stride, int *out, int out_stride)
{
    if (matrix == 0 || out == 0) return -1;
    if (rows < 3 || cols < 3) return -1;
    if (stride < cols || out_stride < (cols - 2)) return -1;

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                const int32_t *base = (const int32_t *)(matrix + (r + dr) * stride + (c - 1));
                vint32m1_t vs0 = __riscv_vle32_v_i32m1(base + 0, vl);
                vint32m1_t vs1 = __riscv_vle32_v_i32m1(base + 1, vl);
                vint32m1_t vs2 = __riscv_vle32_v_i32m1(base + 2, vl);

                vbool32_t mneg0 = __riscv_vmslt_vx_i32m1_b32(vs0, 0, vl);
                vbool32_t mneg1 = __riscv_vmslt_vx_i32m1_b32(vs1, 0, vl);
                vbool32_t mneg2 = __riscv_vmslt_vx_i32m1_b32(vs2, 0, vl);

                vuint32m1_t vu0 = __riscv_vreinterpret_v_i32m1_u32m1(vs0);
                vuint32m1_t vu1 = __riscv_vreinterpret_v_i32m1_u32m1(vs1);
                vuint32m1_t vu2 = __riscv_vreinterpret_v_i32m1_u32m1(vs2);

                vuint32m1_t vabs0 = __riscv_vmerge_vvm_u32m1(vu0, __riscv_vrsub_vx_u32m1(vu0, 0U, vl), mneg0, vl);
                vuint32m1_t vabs1 = __riscv_vmerge_vvm_u32m1(vu1, __riscv_vrsub_vx_u32m1(vu1, 0U, vl), mneg1, vl);
                vuint32m1_t vabs2 = __riscv_vmerge_vvm_u32m1(vu2, __riscv_vrsub_vx_u32m1(vu2, 0U, vl), mneg2, vl);

                vuint32m1_t mind0 = __riscv_vmv_v_x_u32m1(9U, vl);
                vuint32m1_t mind1 = __riscv_vmv_v_x_u32m1(9U, vl);
                vuint32m1_t mind2 = __riscv_vmv_v_x_u32m1(9U, vl);

                vbool32_t mzero0 = __riscv_vmseq_vx_u32m1_b32(vabs0, 0U, vl);
                vbool32_t mzero1 = __riscv_vmseq_vx_u32m1_b32(vabs1, 0U, vl);
                vbool32_t mzero2 = __riscv_vmseq_vx_u32m1_b32(vabs2, 0U, vl);

                mind0 = __riscv_vmerge_vxm_u32m1(mind0, 0U, mzero0, vl);
                mind1 = __riscv_vmerge_vxm_u32m1(mind1, 0U, mzero1, vl);
                mind2 = __riscv_vmerge_vxm_u32m1(mind2, 0U, mzero2, vl);

                for (;;) {
                    vbool32_t mge10 = __riscv_vmsgeu_vx_u32m1_b32(vabs0, 10U, vl);
                    if (__riscv_vcpop_m_b32(mge10, vl) == 0) break;
                    vuint32m1_t d = __riscv_vremu_vx_u32m1(vabs0, 10U, vl);
                    mind0 = __riscv_vminu_vv_u32m1(mind0, d, vl);
                    vabs0 = __riscv_vmerge_vvm_u32m1(vabs0, __riscv_vdivu_vx_u32m1(vabs0, 10U, vl), mge10, vl);
                }
                mind0 = __riscv_vminu_vv_u32m1(mind0, vabs0, vl);

                for (;;) {
                    vbool32_t mge10 = __riscv_vmsgeu_vx_u32m1_b32(vabs1, 10U, vl);
                    if (__riscv_vcpop_m_b32(mge10, vl) == 0) break;
                    vuint32m1_t d = __riscv_vremu_vx_u32m1(vabs1, 10U, vl);
                    mind1 = __riscv_vminu_vv_u32m1(mind1, d, vl);
                    vabs1 = __riscv_vmerge_vvm_u32m1(vabs1, __riscv_vdivu_vx_u32m1(vabs1, 10U, vl), mge10, vl);
                }
                mind1 = __riscv_vminu_vv_u32m1(mind1, vabs1, vl);

                for (;;) {
                    vbool32_t mge10 = __riscv_vmsgeu_vx_u32m1_b32(vabs2, 10U, vl);
                    if (__riscv_vcpop_m_b32(mge10, vl) == 0) break;
                    vuint32m1_t d = __riscv_vremu_vx_u32m1(vabs2, 10U, vl);
                    mind2 = __riscv_vminu_vv_u32m1(mind2, d, vl);
                    vabs2 = __riscv_vmerge_vvm_u32m1(vabs2, __riscv_vdivu_vx_u32m1(vabs2, 10U, vl), mge10, vl);
                }
                mind2 = __riscv_vminu_vv_u32m1(mind2, vabs2, vl);

                vint32m1_t vm0 = __riscv_vreinterpret_v_u32m1_i32m1(mind0);
                vint32m1_t vm1 = __riscv_vreinterpret_v_u32m1_i32m1(mind1);
                vint32m1_t vm2 = __riscv_vreinterpret_v_u32m1_i32m1(mind2);

                vacc = __riscv_vadd_vv_i32m1(vacc, vm0, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vm1, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vm2, vl);
            }

            int32_t *dst = (int32_t *)(out + (r - 1) * out_stride + (c - 1));
            __riscv_vse32_v_i32m1(dst, vacc, vl);
            c += (int)vl;
        }
    }

    return (rows - 2) * (cols - 2);
}
