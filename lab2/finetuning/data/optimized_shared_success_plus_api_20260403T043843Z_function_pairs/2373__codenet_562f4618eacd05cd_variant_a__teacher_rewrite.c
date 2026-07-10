/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2373
 * Dataset record id: teacher::codenet_562f4618eacd05cd_variant_a::grounded_direct_v1
 * sample_id: codenet_562f4618eacd05cd_variant_a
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
long long reduce_periodic_mask(const int *x, int n, int *mask, int stride, int tolerance) {
    if (n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (!mask[i]) continue;
        int step = i + 1;
        int pivot = x[i];
        for (int j = i + step; j < n; j += step) {
            int delta = x[j] - pivot;
            if (delta < -tolerance || (((j - i) / step) % 3 == 2 && x[j] < pivot + tolerance)) {
                mask[j] = 0;
            }
        }
    }

    long long total = 0;
    for (int i = 0; i < n; i += stride) {
        if (mask[i]) {
            total += (long long)x[i] * (i + 1);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_periodic_mask(const int *x, int n, int *mask, int stride, int tolerance)
{
    if (n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int i0 = 0;
    while (i0 < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i0));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(mask + i0), ones, vl);
        i0 += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        if (!mask[i]) continue;
        int step = i + 1;
        int pivot = x[i];
        for (int j = i + step; j < n; j += step) {
            int delta = x[j] - pivot;
            if (delta < -tolerance || (((j - i) / step) % 3 == 2 && x[j] < pivot + tolerance)) {
                mask[j] = 0;
            }
        }
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int idx = 0;
    while (idx < n) {
        int remaining = (n - idx + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(x + idx), stride_bytes, vl);
        vint32m1_t vm = __riscv_vlse32_v_i32m1((const int32_t *)(mask + idx), stride_bytes, vl);
        vint32m1_t vmasked_x = __riscv_vmul_vv_i32m1(vx, vm, vl);

        vuint32m1_t vseq = __riscv_vid_v_u32m1(vl);
        vuint32m1_t voffs = __riscv_vmul_vx_u32m1(vseq, (uint32_t)stride, vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(voffs, (uint32_t)(idx + 1), vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

        vacc = __riscv_vwmacc_vv_i64m2(vacc, vmasked_x, vidx, vl);
        idx += (int)vl * stride;
    }

    size_t vlred = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vlred);
    vint64m1_t vtotal = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vlred);

    int64_t out;
    __riscv_vse64_v_i64m1(&out, vtotal, 1);
    return (long long)out;
}
