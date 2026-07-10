/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2177
 * Dataset record id: teacher::codenet_4efee4c3b6b16d5e_variant_a::grounded_direct_v1
 * sample_id: codenet_4efee4c3b6b16d5e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int compact_strided_signal(const int *src, int n, int stride, int threshold, int *dst, int *prefix_sum)
{
    if (src == 0 || dst == 0 || prefix_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int size = 0;
    while (i < n) {
        int v = *(src + i * stride);
        if (v >= threshold) {
            size++;
        }
        i++;
    }

    if (size == 0) {
        return 0;
    }

    i = 0;
    int written = 0;
    int running = 0;

    while (i < n) {
        int v = *(src + i * stride);

        if (v >= threshold) {
            int adjusted;
            if (written == 0) {
                adjusted = v;
            } else {
                adjusted = v;
                if (adjusted < dst[written - 1]) {
                    adjusted = (adjusted + dst[written - 1]) / 2;
                }
            }

            dst[written] = adjusted;
            running += adjusted;
            prefix_sum[written] = running;
            written++;
        } else if (written > 0 && (i & 1) == 0) {
            dst[written - 1] -= 1;
            running -= 1;
            prefix_sum[written - 1] = running;
        }

        i++;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_strided_signal(const int *src, int n, int stride, int threshold, int *dst, int *prefix_sum)
{
    if (src == 0 || dst == 0 || prefix_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vs =
            __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vbool32_t m = __riscv_vmsge_vx_i32m1_b32(vs, (int32_t)threshold, vl);
        vuint32m1_t vcount = __riscv_vmerge_vxm_u32m1(vzero32, 1u, m, vl);
        vacc = __riscv_vadd_vv_u32m1(vacc, vcount, vl);
        i += (int)vl;
    }

    vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0, 1);
    uint32_t size =
        __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(vacc, vinit, vlmax));

    if (size == 0) {
        return 0;
    }

    int written = 0;
    int running = 0;

    for (int i = 0; i < n; i++) {
        int v = *(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        if (v >= threshold) {
            int adjusted = v;
            if (written > 0 && adjusted < dst[written - 1]) {
                adjusted = (adjusted + dst[written - 1]) / 2;
            }

            dst[written] = adjusted;
            running += adjusted;
            prefix_sum[written] = running;
            written++;
        } else if (written > 0 && (i & 1) == 0) {
            dst[written - 1] -= 1;
            running -= 1;
            prefix_sum[written - 1] = running;
        }
    }

    return written;
}
