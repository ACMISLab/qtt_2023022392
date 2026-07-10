/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3346
 * Dataset record id: teacher::codenet_7f84add074c53a49_variant_a::grounded_direct_v1
 * sample_id: codenet_7f84add074c53a49_variant_a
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
int rebuild_buffer_with_stride(const int *src, int n, int cap, int *dst, int dst_cap, int stride, int limit)
{
    if (src == 0 || dst == 0 || n <= 0 || cap <= 0 || dst_cap <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    int new_cap = (cap <= dst_cap / 2) ? (cap * 2) : dst_cap;
    if (new_cap > dst_cap) {
        new_cap = dst_cap;
    }

    int copied = 0;
    int reduction = 0;

    for (int i = 0; i < n && copied < new_cap; i += stride) {
        int v = src[i];

        if (limit > 0) {
            if (v > limit) {
                v = limit;
            } else if (v < -limit) {
                v = -limit;
            }
        }

        if ((i & 1) == 1) {
            v -= copied;
        } else {
            v += copied;
        }

        dst[copied] = v;
        reduction += v;
        copied++;
    }

    for (int i = copied; i < new_cap; ++i) {
        int prev = (i > 0) ? dst[i - 1] : 0;
        dst[i] = (reduction >= 0) ? (prev + (reduction & 3)) : (prev - ((-reduction) & 3));
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebuild_buffer_with_stride(const int *src, int n, int cap, int *dst, int dst_cap, int stride, int limit)
{
    if (src == 0 || dst == 0 || n <= 0 || cap <= 0 || dst_cap <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (limit < 0) {
        limit = -limit;
    }

    int new_cap = (cap <= dst_cap / 2) ? (cap * 2) : dst_cap;
    if (new_cap > dst_cap) {
        new_cap = dst_cap;
    }

    int max_steps = n / stride;
    if ((n % stride) != 0) {
        max_steps += 1;
    }
    int copied = (max_steps < new_cap) ? max_steps : new_cap;
    int reduction = 0;

    if (copied > 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)copied);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int base = 0;
        while (base < copied) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(copied - base));
            const int *src_i = src + (ptrdiff_t)base * (ptrdiff_t)stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1(src_i, byte_stride, vl);

            if (limit > 0) {
                v = __riscv_vmin_vx_i32m1(v, limit, vl);
                v = __riscv_vmax_vx_i32m1(v, -limit, vl);
            }

            vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
            vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
            vint32m1_t vidx = __riscv_vadd_vx_i32m1(vid, base, vl);

            vint32m1_t vpar = __riscv_vand_vx_i32m1(vidx, stride & 1, vl);
            vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vpar, 0, vl);

            v = __riscv_vadd_vv_i32m1(v, vidx, vl);
            vint32m1_t v2idx = __riscv_vmul_vx_i32m1(vidx, 2, vl);
            v = __riscv_vsub_vv_i32m1_m(modd, v, v2idx, vl);

            __riscv_vse32_v_i32m1((int32_t *)(dst + base), v, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

            base += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        reduction = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    for (int i = copied; i < new_cap; ++i) {
        int prev = (i > 0) ? dst[i - 1] : 0;
        dst[i] = (reduction >= 0) ? (prev + (reduction & 3)) : (prev - ((-reduction) & 3));
    }

    return reduction;
}
