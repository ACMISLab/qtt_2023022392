/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0403
 * Dataset record id: teacher::codenet_087e348171804dd8_variant_a::grounded_direct_v1
 * sample_id: codenet_087e348171804dd8_variant_a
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
int stride_min_prune(const int *input, int *output, unsigned char *active, int n, int stride_bias) {
    int checksum = 0;
    if (n <= 0) {
        return 0;
    }
    if (stride_bias < 1) {
        stride_bias = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int step = stride_bias + (i % stride_bias);
        int min_val = input[i];

        for (int j = i + step; j < n; j += step) {
            int val = input[j];
            if (val < min_val) {
                min_val = val;
            } else {
                active[j] = 0;
            }
        }

        output[i] = min_val;
        checksum += min_val;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_min_prune(const int *input, int *output, unsigned char *active, int n, int stride_bias)
{
    int checksum = 0;
    if (n <= 0) {
        return 0;
    }
    if (stride_bias < 1) {
        stride_bias = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int step = stride_bias + (i % stride_bias);
        int min_val = input[i];
        int j = i + step;

        if (j < n) {
            ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
            ptrdiff_t active_stride = (ptrdiff_t)step;
            while (j < n) {
                int remaining = ((n - 1 - j) / step) + 1;
                if (remaining <= 0) {
                    break;
                }
                if (remaining == 1) {
                    int val = input[j];
                    if (val < min_val) {
                        min_val = val;
                    } else {
                        active[j] = 0;
                    }
                    break;
                }

                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                if (vl < 2) {
                    int val = input[j];
                    if (val < min_val) {
                        min_val = val;
                    } else {
                        active[j] = 0;
                    }
                    j += step;
                    continue;
                }

                vint32m1_t v = __riscv_vlse32_v_i32m1(input + j, byte_stride, vl);
                int base = j;
                size_t rem = vl;

                while (rem) {
                    if (rem == 1) {
                        int val = __riscv_vmv_x_s_i32m1_i32(v);
                        if (val < min_val) {
                            min_val = val;
                        } else {
                            active[base] = 0;
                        }
                        break;
                    }

                    size_t vl_rem = rem;
                    vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v, min_val, vl_rem);
                    long first = __riscv_vfirst_m_b32(mlt, vl_rem);

                    vuint8mf4_t vzero = __riscv_vmv_v_x_u8mf4(0, vl_rem);
                    if (first < 0) {
                        __riscv_vsse8_v_u8mf4(active + base, active_stride, vzero, vl_rem);
                        break;
                    }

                    int t = (int)first;
                    if (t > 0) {
                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl_rem);
                        vbool32_t mpre = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)t, vl_rem);
                        __riscv_vsse8_v_u8mf4_m(mpre, active + base, active_stride, vzero, vl_rem);
                    }

                    int new_min =
                        __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(v, (size_t)t, vl_rem));
                    min_val = new_min;

                    base += (t + 1) * step;
                    v = __riscv_vslidedown_vx_i32m1(v, (size_t)(t + 1), vl_rem);
                    rem -= (size_t)(t + 1);
                }

                j += (int)vl * step;
            }
        }

        output[i] = min_val;
        checksum += min_val;
    }

    return checksum;
}
