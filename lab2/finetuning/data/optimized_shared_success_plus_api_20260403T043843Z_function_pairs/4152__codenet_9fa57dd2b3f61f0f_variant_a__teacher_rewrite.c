/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4152
 * Dataset record id: teacher::codenet_9fa57dd2b3f61f0f_variant_a::grounded_direct_v1
 * sample_id: codenet_9fa57dd2b3f61f0f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int choose_candidate_with_stride(const int *items, const int *candidates, int count, int pivot, int stride, int *distance_accum)
{
    int i;
    int sum = 0;
    int chosen = -1;

    if (!items || !candidates || count <= 0) {
        if (distance_accum) {
            *distance_accum = 0;
        }
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < count; i += stride) {
        int delta = items[i] - pivot;
        if (delta > 0) {
            sum += delta;
            chosen = candidates[i];
            break;
        }
        sum += -delta;
    }

    if (chosen < 0) {
        int last = ((count - 1) / stride) * stride;
        chosen = candidates[last];
    }

    if (distance_accum) {
        *distance_accum = sum;
    }

    return chosen;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_candidate_with_stride(const int *items, const int *candidates, int count, int pivot, int stride, int *distance_accum)
{
    if (!items || !candidates || count <= 0) {
        if (distance_accum) {
            *distance_accum = 0;
        }
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int steps = ((count - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int chosen = -1;
    int found = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)steps);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int logical = 0;
    while (logical < steps) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - logical));
        ptrdiff_t base_off = (ptrdiff_t)logical * (ptrdiff_t)stride;

        vint32m1_t vitems =
            __riscv_vlse32_v_i32m1((const int32_t *)(items + base_off), byte_stride, vl);
        vint32m1_t vcands =
            __riscv_vlse32_v_i32m1((const int32_t *)(candidates + base_off), byte_stride, vl);

        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vitems, pivot, vl);
        vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdelta, 31, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vdelta, vsign, vl), vsign, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vdelta, 0, vl);
        long pos = __riscv_vfirst_m_b32(mpos, vl);
        if (pos < 0) {
            vsum = __riscv_vadd_vv_i32m1(vsum, vabs, vl);
            logical += (int)vl;
            continue;
        }

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vbool32_t mprefix = __riscv_vmsleu_vx_u32m1_b32(vid, (uint32_t)pos, vl);
        vsum = __riscv_vadd_vv_i32m1_m(mprefix, vsum, vabs, vl);

        vint32m1_t vsel = __riscv_vslidedown_vx_i32m1(vcands, (size_t)pos, vl);
        chosen = __riscv_vmv_x_s_i32m1_i32(vsel);
        found = 1;
        break;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);

    if (!found) {
        int last = ((count - 1) / stride) * stride;
        chosen = candidates[last];
    }

    if (distance_accum) {
        *distance_accum = sum;
    }

    return chosen;
}
