/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6639
 * Dataset record id: teacher::codenet_0e4956ad3dd17c90_variant_b::grounded_direct_v1
 * sample_id: codenet_0e4956ad3dd17c90_variant_b
 * split: val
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
int smooth_grid_until_stable(const int *input, int rows, int cols, int max_passes, int tolerance, int *output, int *scratch) {
    if (rows <= 0 || cols <= 0 || max_passes <= 0) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        output[i] = input[i];
        i++;
    }

    int pass = 0;
    while (pass < max_passes) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int idx = r * cols + c;
                if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                    scratch[idx] = output[idx];
                } else {
                    int sum = output[idx]
                            + output[idx - 1]
                            + output[idx + 1]
                            + output[idx - cols]
                            + output[idx + cols];
                    scratch[idx] = sum / 5;
                }
                c++;
            }
            r++;
        }

        int changed = 0;
        i = 0;
        while (i < total) {
            int diff = scratch[i] - output[i];
            if (diff < 0) {
                diff = -diff;
            }
            if (diff > tolerance) {
                changed = 1;
            }
            output[i] = scratch[i];
            i++;
        }

        pass++;
        if (!changed) {
            break;
        }
    }

    return pass;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_grid_until_stable(const int *input, int rows, int cols, int max_passes, int tolerance, int *output, int *scratch)
{
    if (rows <= 0 || cols <= 0 || max_passes <= 0) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(total - i));
        vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(input + i), vl);
        __riscv_vse32_v_i32m4((int32_t *)(output + i), v, vl);
        i += (int)vl;
    }

    int pass = 0;
    while (pass < max_passes) {
        int r = 0;
        while (r < rows) {
            int base = r * cols;

            if (r == 0 || r == rows - 1 || cols <= 2) {
                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
                    vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(output + base + c), vl);
                    __riscv_vse32_v_i32m4((int32_t *)(scratch + base + c), v, vl);
                    c += (int)vl;
                }
            } else {
                scratch[base] = output[base];

                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)((cols - 1) - c));
                    const int *center_ptr = output + base + c;

                    vint32m4_t vcenter = __riscv_vle32_v_i32m4((const int32_t *)center_ptr, vl);
                    vint32m4_t vleft = __riscv_vle32_v_i32m4((const int32_t *)(center_ptr - 1), vl);
                    vint32m4_t vright = __riscv_vle32_v_i32m4((const int32_t *)(center_ptr + 1), vl);
                    vint32m4_t vup = __riscv_vle32_v_i32m4((const int32_t *)(center_ptr - cols), vl);
                    vint32m4_t vdown = __riscv_vle32_v_i32m4((const int32_t *)(center_ptr + cols), vl);

                    vint32m4_t vsum = __riscv_vadd_vv_i32m4(vcenter, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m4(vsum, vright, vl);
                    vsum = __riscv_vadd_vv_i32m4(vsum, vup, vl);
                    vsum = __riscv_vadd_vv_i32m4(vsum, vdown, vl);

                    vint32m4_t vhigh = __riscv_vmulh_vx_i32m4(vsum, (int32_t)0x66666667, vl);
                    vint32m4_t vq0 = __riscv_vsra_vx_i32m4(vhigh, 1, vl);
                    vint32m4_t vsign = __riscv_vsra_vx_i32m4(vsum, 31, vl);
                    vint32m4_t vcorr = __riscv_vand_vx_i32m4(vsign, 1, vl);
                    vint32m4_t vq = __riscv_vadd_vv_i32m4(vq0, vcorr, vl);

                    __riscv_vse32_v_i32m4((int32_t *)(scratch + base + c), vq, vl);

                    c += (int)vl;
                }

                scratch[base + cols - 1] = output[base + cols - 1];
            }

            r++;
        }

        int changed = 0;
        i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(total - i));
            vint32m4_t vnew = __riscv_vle32_v_i32m4((const int32_t *)(scratch + i), vl);
            vint32m4_t vold = __riscv_vle32_v_i32m4((const int32_t *)(output + i), vl);

            vint32m4_t vdiff = __riscv_vsub_vv_i32m4(vnew, vold, vl);
            vint32m4_t vsign = __riscv_vsra_vx_i32m4(vdiff, 31, vl);
            vint32m4_t vx = __riscv_vxor_vv_i32m4(vdiff, vsign, vl);
            vint32m4_t vabs = __riscv_vsub_vv_i32m4(vx, vsign, vl);

            vbool8_t mchg = __riscv_vmsgt_vx_i32m4_b8(vabs, tolerance, vl);
            if (__riscv_vfirst_m_b8(mchg, vl) >= 0) {
                changed = 1;
            }

            __riscv_vse32_v_i32m4((int32_t *)(output + i), vnew, vl);
            i += (int)vl;
        }

        pass++;
        if (!changed) {
            break;
        }
    }

    return pass;
}
