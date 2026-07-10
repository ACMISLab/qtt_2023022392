/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4004
 * Dataset record id: teacher::codenet_9a2f45eae123f039_variant_a::grounded_direct_v1
 * sample_id: codenet_9a2f45eae123f039_variant_a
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
int condense_signed_strided(int *arr, int n, int stride, int clamp)
{
    int i;
    int anchor = -1;
    int energy = 0;

    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (clamp < 0) {
        clamp = -clamp;
    }

    for (i = 0; i < n; i += stride) {
        if (arr[i] != 0) {
            anchor = i;
            break;
        }
    }
    if (anchor < 0) {
        return 0;
    }

    for (i = anchor + stride; i < n; i += stride) {
        if (arr[i] == 0) {
            continue;
        }

        if ((arr[anchor] > 0 && arr[i] > 0) || (arr[anchor] < 0 && arr[i] < 0)) {
            arr[anchor] += arr[i];
            arr[i] = 0;

            if (clamp > 0) {
                if (arr[anchor] > clamp) {
                    arr[anchor] = clamp;
                } else if (arr[anchor] < -clamp) {
                    arr[anchor] = -clamp;
                }
            }
        } else {
            anchor = i;
        }
    }

    for (i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v < 0) {
            energy -= v;
        } else {
            energy += v;
        }
    }

    for (i = 0; i < n; ++i) {
        if (stride > 1 && (i % stride) != 0 && arr[i] != 0) {
            if (arr[i] > 0) {
                arr[i] -= 1;
            } else {
                arr[i] += 1;
            }
        }
    }

    return energy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int condense_signed_strided(int *arr, int n, int stride, int clamp)
{
    int anchor = -1;
    int energy = 0;

    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (clamp < 0) {
        clamp = -clamp;
    }

    for (int i = 0; i < n; i += stride) {
        if (arr[i] != 0) {
            anchor = i;
            break;
        }
    }

    if (anchor < 0) {
        return 0;
    }

    int anchor_val = arr[anchor];
    for (int i = anchor + stride; i < n; i += stride) {
        int v = arr[i];
        if (v == 0) {
            continue;
        }

        if ((anchor_val > 0 && v > 0) || (anchor_val < 0 && v < 0)) {
            anchor_val += v;
            arr[i] = 0;

            if (clamp > 0) {
                if (anchor_val > clamp) {
                    anchor_val = clamp;
                } else if (anchor_val < -clamp) {
                    anchor_val = -clamp;
                }
            }
            arr[anchor] = anchor_val;
        } else {
            anchor = i;
            anchor_val = v;
        }
    }

    {
        const size_t count = ((size_t)(unsigned)n + (size_t)(unsigned)stride - 1u) / (size_t)(unsigned)stride;
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (size_t j = 0; j < count;) {
            size_t vl = __riscv_vsetvl_e32m1(count - j);
            const int32_t *base = (const int32_t *)(arr + (ptrdiff_t)j * (ptrdiff_t)stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);
            j += vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

        int32_t sum = 0;
        const size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&sum, vred, vl1);
        energy = (int)sum;
    }

    if (stride > 1) {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        for (int r = 1; r < stride && r < n; ++r) {
            const size_t count = ((size_t)(unsigned)(n - r) + (size_t)(unsigned)stride - 1u) /
                                 (size_t)(unsigned)stride;
            for (size_t j = 0; j < count;) {
                size_t vl = __riscv_vsetvl_e32m1(count - j);
                int32_t *base = (int32_t *)(arr + r + (ptrdiff_t)j * (ptrdiff_t)stride);
                vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);

                const vint32m1_t vdec = __riscv_vsub_vx_i32m1(v, 1, vl);
                const vint32m1_t vinc = __riscv_vadd_vx_i32m1(v, 1, vl);

                vint32m1_t vout = v;
                vout = __riscv_vmerge_vvm_i32m1(vout, vdec, mpos, vl);
                vout = __riscv_vmerge_vvm_i32m1(vout, vinc, mneg, vl);

                __riscv_vsse32_v_i32m1(base, byte_stride, vout, vl);
                j += vl;
            }
        }
    }

    return energy;
}
