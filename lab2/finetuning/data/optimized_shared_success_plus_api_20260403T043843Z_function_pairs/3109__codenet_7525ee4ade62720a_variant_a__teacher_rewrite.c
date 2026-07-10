/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3109
 * Dataset record id: teacher::codenet_7525ee4ade62720a_variant_a::grounded_direct_v1
 * sample_id: codenet_7525ee4ade62720a_variant_a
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
int stride_filter_rank_sum(int *data, int n, int stride, int cutoff)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int kept = 0;
    for (int idx = 0; idx < n; idx += stride) {
        int v = data[idx];
        if (v > cutoff) {
            int pos = kept;
            while (pos > 0 && data[(pos - 1) * stride] < v) {
                data[pos * stride] = data[(pos - 1) * stride];
                pos--;
            }
            data[pos * stride] = v;
            kept++;
        }
    }

    int total = 0;
    for (int i = 0; i < kept; i++) {
        int value = data[i * stride];
        if (value & 1) {
            total += value * (i + 1);
        } else {
            total += value;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_filter_rank_sum(int *data, int n, int stride, int cutoff)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int kept = 0;

    for (int idx = 0; idx < n; idx += stride) {
        int v = data[idx];
        if (v > cutoff) {
            int pos = kept;
            while (pos > 0 && data[(pos - 1) * stride] < v) {
                data[pos * stride] = data[(pos - 1) * stride];
                pos--;
            }
            data[pos * stride] = v;
            kept++;
        }
    }

    if (kept <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)kept);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < kept; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(kept - i));
        vint32m1_t vv =
            __riscv_vlse32_v_i32m1((const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vv, 1, vl);
        vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vv, vidx, vl);
        vint32m1_t vterm = __riscv_vmerge_vvm_i32m1(vv, vprod, odd, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vterm, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
