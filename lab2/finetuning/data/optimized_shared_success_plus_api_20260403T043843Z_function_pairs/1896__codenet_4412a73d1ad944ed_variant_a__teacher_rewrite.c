/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1896
 * Dataset record id: teacher::codenet_4412a73d1ad944ed_variant_a::grounded_direct_v1
 * sample_id: codenet_4412a73d1ad944ed_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int apply_strided_clamped_updates(int *bit, int n, const int *updates, int count, int stride, int clamp) {
    if (!bit || !updates || n <= 0 || count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (clamp < 0) {
        clamp = 0;
    }

    int i = 0;
    int src = 0;
    int applied = 0;

    while (i < count && i < n) {
        int delta = updates[src];
        if (delta > clamp) {
            delta = clamp;
        } else if (delta < -clamp) {
            delta = -clamp;
        }

        if (delta != 0) {
            int pos = i + 1;
            while (pos <= n) {
                bit[pos] += delta;
                pos += pos & -pos;
            }
            applied += delta;
        }

        src += stride;
        i++;
    }

    return applied;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_strided_clamped_updates(int *bit, int n, const int *updates, int count, int stride, int clamp)
{
    if (!bit || !updates || n <= 0 || count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (clamp < 0) {
        clamp = 0;
    }

    int limit = count < n ? count : n;
    if (limit <= 0) {
        return 0;
    }

    int *inc = (int *)calloc((size_t)n + 1, sizeof(int));
    if (!inc) {
        int i = 0;
        int src = 0;
        int applied = 0;
        while (i < count && i < n) {
            int delta = updates[src];
            if (delta > clamp) {
                delta = clamp;
            } else if (delta < -clamp) {
                delta = -clamp;
            }
            if (delta != 0) {
                int pos = i + 1;
                while (pos <= n) {
                    bit[pos] += delta;
                    pos += pos & -pos;
                }
                applied += delta;
            }
            src += stride;
            i++;
        }
        return applied;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
        vint32m1_t vdelta =
            __riscv_vlse32_v_i32m1(updates + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        if (clamp != 0) {
            vdelta = __riscv_vmin_vx_i32m1(vdelta, clamp, vl);
            vdelta = __riscv_vmax_vx_i32m1(vdelta, -clamp, vl);
        } else {
            vdelta = __riscv_vmv_v_x_i32m1(0, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(inc + 1 + i), vdelta, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vdelta, vl);
        i += (int)vl;
    }

    for (int idx = 1; idx <= n; ++idx) {
        int j = idx + (idx & -idx);
        if (j <= n) {
            inc[j] += inc[idx];
        }
    }

    i = 1;
    while (i <= n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));
        vint32m1_t vbit = __riscv_vle32_v_i32m1((const int32_t *)(bit + i), vl);
        vint32m1_t vinc = __riscv_vle32_v_i32m1((const int32_t *)(inc + i), vl);
        vbit = __riscv_vadd_vv_i32m1(vbit, vinc, vl);
        __riscv_vse32_v_i32m1((int32_t *)(bit + i), vbit, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out[1];
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(out, vred, vl1);
    int applied = (int)out[0];

    free(inc);
    return applied;
}
