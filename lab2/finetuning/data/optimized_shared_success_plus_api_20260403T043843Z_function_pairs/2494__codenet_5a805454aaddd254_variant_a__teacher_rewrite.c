/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2494
 * Dataset record id: teacher::codenet_5a805454aaddd254_variant_a::grounded_direct_v1
 * sample_id: codenet_5a805454aaddd254_variant_a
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
long long lane_descend_clip_reduce(int *a, int n, int stride, int clip_limit) {
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long shift_count = 0;
    for (int lane = 0; lane < stride && lane < n; ++lane) {
        for (int i = lane + stride; i < n; i += stride) {
            int key = a[i];
            int j = i - stride;
            while (j >= lane && a[j] < key) {
                a[j + stride] = a[j];
                j -= stride;
                shift_count++;
            }
            a[j + stride] = key;
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        int v = a[i];
        if (v > clip_limit) {
            sum += (long long)(v - clip_limit);
            a[i] = clip_limit;
        } else {
            sum += v;
        }
    }

    return sum + shift_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long lane_descend_clip_reduce(int *a, int n, int stride, int clip_limit)
{
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long shift_count = 0;
    for (int lane = 0; lane < stride && lane < n; ++lane) {
        for (int i = lane + stride; i < n; i += stride) {
            int key = a[i];
            int j = i - stride;
            while (j >= lane && a[j] < key) {
                a[j + stride] = a[j];
                j -= stride;
                shift_count++;
            }
            a[j + stride] = key;
        }
    }

    const size_t n_sz = (size_t)n;
    const int clip = clip_limit;
    size_t i = 0;
    const size_t vl = __riscv_vsetvl_e64m2(n_sz);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

    for (; i + vl <= n_sz; i += vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1(a + i, vl);
        vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(v, clip, vl);
        vint32m1_t contrib = __riscv_vsub_vx_i32m1_m(gt, v, clip, vl);

        vint64m2_t contrib64 = __riscv_vwadd_vx_i64m2(contrib, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, contrib64, vl);

        vint32m1_t vclipped = __riscv_vmin_vx_i32m1(v, clip, vl);
        __riscv_vse32_v_i32m1(a + i, vclipped, vl);
    }

    if (i < n_sz) {
        const size_t rem = n_sz - i;
        const vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)rem, vl);

        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, a + i, vl);
        vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(v, clip, vl);
        vint32m1_t contrib = __riscv_vsub_vx_i32m1_m(gt, v, clip, vl);

        vint64m2_t contrib64 = __riscv_vwadd_vx_i64m2(contrib, 0, vl);
        vacc = __riscv_vadd_vv_i64m2_m(m, vacc, contrib64, vl);

        vint32m1_t vclipped = __riscv_vmin_vx_i32m1(v, clip, vl);
        __riscv_vse32_v_i32m1_m(m, a + i, vclipped, vl);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0LL, 1);
    vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

    return sum + shift_count;
}
