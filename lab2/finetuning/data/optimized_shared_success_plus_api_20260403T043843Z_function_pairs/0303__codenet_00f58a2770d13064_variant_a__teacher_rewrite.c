/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0303
 * Dataset record id: teacher::codenet_00f58a2770d13064_variant_a::grounded_direct_v1
 * sample_id: codenet_00f58a2770d13064_variant_a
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
int reduce_strided_residual(const int *lhs, const int *rhs, int n, int stride) {
    int acc = 0;
    if (lhs == 0 || rhs == 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            int block = (i * 100 + j * 10) * stride;
            for (int k = 0; k < 10; ++k) {
                int tail = n - i - j - k;
                int left = lhs[block + k * stride];
                if ((unsigned)tail < 10u) {
                    int right = rhs[(j * 10 + tail) * stride];
                    if (left >= right) {
                        acc += left - right;
                    } else {
                        acc += right - left;
                    }
                } else if (left > 0) {
                    acc += left;
                }
            }
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_residual(const int *lhs, const int *rhs, int n, int stride)
{
    int acc = 0;
    if (lhs == 0 || rhs == 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t neg_byte_stride = -byte_stride;

    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            int block = (i * 100 + j * 10) * stride;
            int base_tail = n - i - j;

            if (base_tail < 0 || base_tail > 18) {
                int remaining = 10;
                const int32_t *lptr = (const int32_t *)(lhs + block);
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vleft = __riscv_vlse32_v_i32m1(lptr, byte_stride, vl);
                    vint32m1_t vpos = __riscv_vmax_vx_i32m1(vleft, 0, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vpos, vzero, vl);
                    int tmp = 0;
                    __riscv_vse32_v_i32m1((int32_t *)&tmp, vsum, 1);
                    acc += tmp;

                    lptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
                    remaining -= (int)vl;
                }
                continue;
            }

            int ks = base_tail - 9;
            if (ks < 0) ks = 0;
            int ke = base_tail;
            if (ke > 9) ke = 9;

            if (ks > 0) {
                int remaining = ks;
                const int32_t *lptr = (const int32_t *)(lhs + block);
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vleft = __riscv_vlse32_v_i32m1(lptr, byte_stride, vl);
                    vint32m1_t vpos = __riscv_vmax_vx_i32m1(vleft, 0, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vpos, vzero, vl);
                    int tmp = 0;
                    __riscv_vse32_v_i32m1((int32_t *)&tmp, vsum, 1);
                    acc += tmp;

                    lptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
                    remaining -= (int)vl;
                }
            }

            {
                int in_len = ke - ks + 1;
                int remaining = in_len;
                const int32_t *lptr = (const int32_t *)(lhs + block + ks * stride);
                int tail_start = base_tail - ks;
                const int32_t *rptr = (const int32_t *)(rhs + (j * 10 + tail_start) * stride);

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vleft = __riscv_vlse32_v_i32m1(lptr, byte_stride, vl);
                    vint32m1_t vright = __riscv_vlse32_v_i32m1(rptr, neg_byte_stride, vl);

                    vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vleft, vright, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
                    vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);

                    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vabs, vzero, vl);
                    int tmp = 0;
                    __riscv_vse32_v_i32m1((int32_t *)&tmp, vsum, 1);
                    acc += tmp;

                    lptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
                    rptr -= (ptrdiff_t)vl * (ptrdiff_t)stride;
                    remaining -= (int)vl;
                }
            }

            if (ke < 9) {
                int start = ke + 1;
                int len = 10 - start;
                int remaining = len;
                const int32_t *lptr = (const int32_t *)(lhs + block + start * stride);
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vleft = __riscv_vlse32_v_i32m1(lptr, byte_stride, vl);
                    vint32m1_t vpos = __riscv_vmax_vx_i32m1(vleft, 0, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vpos, vzero, vl);
                    int tmp = 0;
                    __riscv_vse32_v_i32m1((int32_t *)&tmp, vsum, 1);
                    acc += tmp;

                    lptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
                    remaining -= (int)vl;
                }
            }
        }
    }

    return acc;
}
