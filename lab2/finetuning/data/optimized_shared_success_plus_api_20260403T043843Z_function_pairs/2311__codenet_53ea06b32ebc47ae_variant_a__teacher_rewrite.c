/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2311
 * Dataset record id: teacher::codenet_53ea06b32ebc47ae_variant_a::grounded_direct_v1
 * sample_id: codenet_53ea06b32ebc47ae_variant_a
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
int build_unmarked_prefix_from_steps(const int *steps, int step_count, int limit, unsigned char *mark, int *prefix_unmarked) {
    if (limit <= 0 || steps == 0 || mark == 0 || prefix_unmarked == 0) {
        return 0;
    }

    for (int i = 0; i < limit; ++i) {
        mark[i] = 0;
    }

    for (int s = 0; s < step_count; ++s) {
        int step = steps[s];
        if (step < 2) {
            continue;
        }
        for (int idx = step; idx < limit; idx += step) {
            if (mark[idx] == 0) {
                mark[idx] = 1;
            } else if (((idx / step) & 1) == 0) {
                mark[idx] = 2;
            }
        }
    }

    int running = 0;
    for (int i = 0; i < limit; ++i) {
        if (mark[i] == 0) {
            ++running;
        }
        prefix_unmarked[i] = running;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_unmarked_prefix_from_steps(const int *steps, int step_count, int limit, unsigned char *mark, int *prefix_unmarked)
{
    if (limit <= 0 || steps == 0 || mark == 0 || prefix_unmarked == 0) {
        return 0;
    }

    uint8_t *m = (uint8_t *)mark;

    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(limit - i));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(m + i, vz, vl);
        i += (int)vl;
    }

    for (int s = 0; s < step_count; ++s) {
        int step = steps[s];
        if (step < 2) {
            continue;
        }

        int count = (limit - 1) / step;
        if (count <= 0) {
            continue;
        }
        ptrdiff_t stride = (ptrdiff_t)step * (ptrdiff_t)2;
        int odd_count = (count + 1) >> 1;
        int even_count = count >> 1;

        if (odd_count > 0) {
            uint8_t *base = m + step;
            int j = 0;
            while (j < odd_count) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)(odd_count - j));
                uint8_t *p = base + (ptrdiff_t)j * stride;
                vuint8m8_t cur = __riscv_vlse8_v_u8m8(p, stride, vl);
                vbool1_t mask0 = __riscv_vmseq_vx_u8m8_b1(cur, 0, vl);
                vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
                __riscv_vsse8_v_u8m8_m(mask0, p, stride, vone, vl);
                j += (int)vl;
            }
        }

        if (even_count > 0) {
            uint8_t *base = m + step * 2;
            int j = 0;
            while (j < even_count) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)(even_count - j));
                uint8_t *p = base + (ptrdiff_t)j * stride;
                vuint8m8_t cur = __riscv_vlse8_v_u8m8(p, stride, vl);
                vbool1_t mask0 = __riscv_vmseq_vx_u8m8_b1(cur, 0, vl);
                vbool1_t masknz = __riscv_vmsne_vx_u8m8_b1(cur, 0, vl);
                vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
                vuint8m8_t vtwo = __riscv_vmv_v_x_u8m8(2, vl);
                __riscv_vsse8_v_u8m8_m(mask0, p, stride, vone, vl);
                __riscv_vsse8_v_u8m8_m(masknz, p, stride, vtwo, vl);
                j += (int)vl;
            }
        }
    }

    int running = 0;
    for (int i = 0; i < limit; ++i) {
        if (mark[i] == 0) {
            ++running;
        }
        prefix_unmarked[i] = running;
    }

    return running;
}
